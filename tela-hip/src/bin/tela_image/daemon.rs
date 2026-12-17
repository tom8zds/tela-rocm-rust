//! Synchronous tela-compatible image API. Only the worker thread owns HIP objects.
use super::{
    canvas, edit, generate,
    request::{ImageRequest, Options},
    session, Image, Session,
};
use axum::{
    extract::{rejection::JsonRejection, DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{mpsc, oneshot};

struct Job {
    request: Option<ImageRequest>, // None releases cached weights.
    pictures: Vec<Vec<u8>>,
    canvas: Option<canvas::Input>,
    reply: oneshot::Sender<ApiResult<Option<Image>>>,
}

#[derive(Default)]
struct Status {
    active: AtomicBool,
    renders: AtomicU64,
    requests: AtomicU64,
    snapshot: Mutex<Value>,
}

impl Status {
    fn update(&self, s: &Session) {
        let (free, total) = tela_hip::vram_info();
        *self.snapshot.lock().unwrap() = json!({
            "gpu":env!("TELA_COMPILED_ARCH"),"vram_free_mb":free >> 20,"vram_total_mb":total >> 20,
            "residency":s.memory.report(&Default::default())
        });
    }
}

struct Service {
    tx: mpsc::Sender<Job>,
    status: Arc<Status>,
    model: String,
    base: String,
    images: Mutex<VecDeque<(String, axum::body::Bytes)>>,
    key: Option<String>,
    defaults: Options,
}
type Shared = Arc<Service>;

type ApiResult<T> = Result<T, ApiError>;
#[derive(Debug)]
struct ApiError(StatusCode, String);
fn bad(message: impl Into<String>) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, message.into())
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let kind = if self.0.is_server_error() {
            "server_error"
        } else {
            "invalid_request_error"
        };
        (
            self.0,
            Json(json!({"error":{"type":kind,"message":self.1,"code":self.0.as_u16()}})),
        )
            .into_response()
    }
}

impl Service {
    fn authorize(&self, headers: &HeaderMap) -> ApiResult<()> {
        if let Some(key) = &self.key {
            let header = |name: &str| headers.get(name).and_then(|h| h.to_str().ok());
            let bearer = header("authorization").and_then(|s| s.strip_prefix("Bearer "));
            if bearer != Some(key.as_str()) && header("x-api-key") != Some(key.as_str()) {
                return Err(ApiError(
                    StatusCode::UNAUTHORIZED,
                    "API key required".into(),
                ));
            }
        }
        Ok(())
    }
    fn model_ok(&self, name: &str) -> bool {
        name == self.model
            || matches!(name, "tela" | "default")
            || self.model.strip_suffix(".safetensors") == Some(name)
    }
    fn card(&self) -> Value {
        json!({"id":self.model,"object":"model","owned_by":"tela","created":0})
    }
    async fn submit(
        &self,
        request: Option<ImageRequest>,
        pictures: Vec<Vec<u8>>,
        canvas: Option<canvas::Input>,
    ) -> ApiResult<Option<Image>> {
        let (send, receive) = oneshot::channel();
        self.tx
            .try_send(Job {
                request,
                pictures,
                canvas,
                reply: send,
            })
            .map_err(|_| {
                ApiError(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "render queue full or worker offline".into(),
                )
            })?;
        receive
            .await
            .map_err(|_| ApiError(StatusCode::SERVICE_UNAVAILABLE, "worker offline".into()))?
    }
    fn snapshot(&self) -> Value {
        let mut v = self.status.snapshot.lock().unwrap().clone();
        let ok = !self.tx.is_closed();
        v["ok"] = json!(ok);
        v["ready"] = json!(ok);
        v["version"] = json!(env!("CARGO_PKG_VERSION"));
        v["status"] = json!(if ok { "ok" } else { "offline" });
        v["renders"] = json!(self.status.renders.load(Ordering::Relaxed));
        v["jobs_queued"] = json!(self.tx.max_capacity() - self.tx.capacity());
        v["jobs_in_progress"] = json!(u8::from(self.status.active.load(Ordering::Relaxed)));
        v
    }
}

async fn health(State(s): State<Shared>) -> Json<Value> {
    Json(s.snapshot())
}
async fn live() -> Json<Value> {
    Json(json!({"status":"ok","alive":true}))
}
async fn ready(State(s): State<Shared>) -> (StatusCode, Json<Value>) {
    let ok = !s.tx.is_closed();
    (
        if ok {
            StatusCode::OK
        } else {
            StatusCode::SERVICE_UNAVAILABLE
        },
        Json(json!({"ready":ok,"status":if ok {"ok"}else{"offline"}})),
    )
}
async fn metrics(State(s): State<Shared>) -> String {
    let v = s.snapshot();
    format!("tela_ready {}\ntela_jobs_queued {}\ntela_jobs_active {}\ntela_requests_total {}\ntela_renders_total {}\ntela_vram_free_bytes {}\ntela_host_resident_bytes {}\n",
        u8::from(!s.tx.is_closed()),v["jobs_queued"],v["jobs_in_progress"],s.status.requests.load(Ordering::Relaxed),v["renders"],v["vram_free_mb"].as_u64().unwrap_or(0)<<20,v["residency"]["host_resident_bytes"])
}
async fn list_models(State(s): State<Shared>, h: HeaderMap) -> ApiResult<Json<Value>> {
    s.authorize(&h)?;
    Ok(Json(json!({"object":"list","data":[s.card()]})))
}
async fn model(
    State(s): State<Shared>,
    h: HeaderMap,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    s.authorize(&h)?;
    if !s.model_ok(&id) {
        return Err(ApiError(StatusCode::NOT_FOUND, "model not loaded".into()));
    }
    Ok(Json(s.card()))
}
async fn free(State(s): State<Shared>, h: HeaderMap) -> ApiResult<Json<Value>> {
    s.authorize(&h)?;
    s.submit(None, Vec::new(), None).await?;
    s.images.lock().unwrap().clear();
    Ok(Json(s.snapshot()))
}
async fn content(
    State(s): State<Shared>,
    h: HeaderMap,
    Path(id): Path<String>,
) -> ApiResult<Response> {
    s.authorize(&h)?;
    let images = s.images.lock().unwrap();
    let image = images
        .iter()
        .find(|(key, _)| key == &id)
        .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "image expired or not found".into()))?;
    Ok(([("content-type", "image/png")], image.1.clone()).into_response())
}

struct Request {
    image: ImageRequest,
    seed: u64,
    url: bool,
}

fn image_request(
    s: &Service,
    mut body: Value,
    canvas: bool,
    references: bool,
) -> ApiResult<Request> {
    let mut options = s.defaults.clone();
    if let Some(fields) = body.as_object_mut() {
        if canvas {
            if let Some(v) = fields.remove("denoise") {
                options.denoise = Some(
                    v.as_f64()
                        .filter(|&x| x > 0. && x <= 1.)
                        .ok_or_else(|| bad("denoise must be in (0,1]"))? as f32,
                );
            }
            if let Some(v) = fields.remove("diff_diffusion") {
                options.differential = Some(
                    v.as_str()
                        .ok_or_else(|| bad("invalid diff_diffusion"))?
                        .to_owned(),
                );
            }
        }
        if references {
            if let Some(v) = fields.remove("ref_edge") {
                options.ref_edge = v
                    .as_u64()
                    .and_then(|v| v.try_into().ok())
                    .ok_or_else(|| bad("invalid ref_edge"))?;
            }
        }
    }
    let obj = body
        .as_object()
        .ok_or_else(|| bad("expected a JSON object"))?;
    for key in obj.keys() {
        if !matches!(
            key.as_str(),
            "model"
                | "prompt"
                | "n"
                | "size"
                | "width"
                | "height"
                | "seed"
                | "steps"
                | "noise"
                | "response_format"
                | "output_format"
                | "cfg"
                | "stream"
                | "user"
        ) {
            return Err(bad(format!("unsupported field {key}")));
        }
    }
    if let Some(m) = obj.get("model").filter(|v| !v.is_null()) {
        if !m.as_str().is_some_and(|v| s.model_ok(v)) {
            return Err(ApiError(StatusCode::NOT_FOUND, "model not loaded".into()));
        }
    }
    if obj.get("n").is_some_and(|n| n.as_u64() != Some(1))
        || obj.get("cfg").is_some_and(|n| n.as_f64() != Some(1.))
        || obj
            .get("stream")
            .is_some_and(|b| b.as_bool() != Some(false))
    {
        return Err(bad("only n=1, cfg=1 and stream=false are supported"));
    }
    if obj.get("output_format").is_some_and(|f| f != "png") {
        return Err(bad("only PNG output is supported"));
    }
    let url = match obj.get("response_format") {
        None => false,
        Some(v) if v == "b64_json" => false,
        Some(v) if v == "url" => true,
        _ => return Err(bad("response_format must be b64_json or url")),
    };
    let prompt = body["prompt"]
        .as_str()
        .filter(|p| !p.trim().is_empty() && !p.starts_with("--") && p.len() <= 8192)
        .ok_or_else(|| bad("a nonempty prompt up to 8192 bytes is required"))?;
    let (width, height) = match (obj.get("width"), obj.get("height"), obj.get("size")) {
        (Some(w), Some(h), _) => (w.as_u64().unwrap_or(0), h.as_u64().unwrap_or(0)),
        (None, None, Some(v)) if v != "auto" => {
            let (w, h) = v
                .as_str()
                .and_then(|s| s.split_once('x'))
                .ok_or_else(|| bad("size must be WIDTHxHEIGHT"))?;
            (w.parse().unwrap_or(0), h.parse().unwrap_or(0))
        }
        (None, None, _) => (options.width as u64, options.height as u64),
        _ => return Err(bad("supply both width and height")),
    };
    let max_side = super::image_check::MAX_SIDE as u64;
    let max_patches = super::image_check::MAX_PATCHES as u64;
    if !(1..=max_side).contains(&width) || !(1..=max_side).contains(&height)
        || width.div_ceil(32) * height.div_ceil(32) > max_patches
    {
        return Err(bad(format!("image exceeds {max_side} per side or {max_patches} target patches")));
    }
    let noise = match obj.get("noise") {
        Some(v) => v
            .as_str()
            .ok_or_else(|| bad("noise must be gaussian or uniform"))?
            .to_owned(),
        None => options.noise,
    };
    let seed = match obj.get("seed") {
        Some(v) => v
            .as_u64()
            .ok_or_else(|| bad("seed must be an unsigned integer"))?,
        None => {
            let n = getrandom::u64().map_err(|_| {
                ApiError(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "random seed unavailable".into(),
                )
            })?;
            if noise == "uniform" {
                n & 0xffffffff
            } else {
                n
            }
        }
    };
    if let Some(v) = obj.get("steps") {
        options.steps = v
            .as_u64()
            .and_then(|n| n.try_into().ok())
            .ok_or_else(|| bad("steps must be an integer"))?;
    }
    options.prompt = prompt.to_owned();
    options.width = width as usize;
    options.height = height as usize;
    options.noise = noise;
    options.seed = seed;
    options.preview.mode = Some("off".into());
    let image = options.validate(canvas).map_err(|e| bad(e.to_string()))?;
    Ok(Request { image, seed, url })
}

async fn images(
    State(s): State<Shared>,
    h: HeaderMap,
    body: Result<Json<Value>, JsonRejection>,
) -> ApiResult<Json<Value>> {
    s.authorize(&h)?;
    let Json(body) = body.map_err(|e| ApiError(e.status(), e.body_text()))?;
    respond(s, body, Vec::new(), None).await
}

// Keep uploads in request order, never resolve user-provided file names or URLs.
fn push_picture(pictures: &mut Vec<Vec<u8>>, bytes: Vec<u8>) -> ApiResult<()> {
    // A later multipart field can promote image[0] to the canvas. Reserve
    // one slot until we have read the mask and denoise fields.
    if pictures.len() > edit::MAX_IMAGES {
        return Err(bad("at most four reference images"));
    }
    edit::validate(&bytes).map_err(|e| bad(e.to_string()))?;
    pictures.push(bytes);
    Ok(())
}

fn data_uri(v: &Value) -> ApiResult<Vec<u8>> {
    let (mime, encoded) = v
        .as_str()
        .and_then(|v| v.split_once(','))
        .ok_or_else(|| bad("expected image data URI"))?;
    if !matches!(
        mime,
        "data:image/png;base64" | "data:image/jpeg;base64" | "data:image/webp;base64"
    ) {
        return Err(bad("expected PNG, JPEG or WebP data URI"));
    }
    STANDARD
        .decode(encoded)
        .map_err(|_| bad("invalid base64 reference image"))
}

async fn edits(State(s): State<Shared>, req: axum::extract::Request) -> ApiResult<Json<Value>> {
    use axum::extract::{FromRequest, Multipart};
    s.authorize(req.headers())?;
    let mut pictures = Vec::new();
    let mut canvas = None;
    let mut mask = None;
    let mut body = json!({});
    if req
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("multipart/form-data"))
    {
        let mut fields = Multipart::from_request(req, &())
            .await
            .map_err(|e| bad(e.to_string()))?;
        while let Some(field) = fields
            .next_field()
            .await
            .map_err(|e| ApiError(e.status(), e.to_string()))?
        {
            let key = field
                .name()
                .ok_or_else(|| bad("missing multipart field name"))?
                .to_string();
            if matches!(
                key.as_str(),
                "image" | "image[]" | "images" | "ref" | "refs" | "mask" | "canvas"
            ) {
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| ApiError(e.status(), e.to_string()))?;
                if key == "mask" || key == "canvas" {
                    edit::validate(&bytes).map_err(|e| bad(e.to_string()))?;
                    let dst = if key == "mask" {
                        &mut mask
                    } else {
                        &mut canvas
                    };
                    if dst.replace(bytes.to_vec()).is_some() {
                        return Err(bad(format!("duplicate {key}")));
                    }
                } else {
                    push_picture(&mut pictures, bytes.to_vec())?;
                }
            } else {
                if body.get(&key).is_some() {
                    return Err(bad("duplicate form field"));
                }
                let text = field.text().await.map_err(|e| bad(e.to_string()))?;
                body[&key] = if matches!(
                    key.as_str(),
                    "n" | "width"
                        | "height"
                        | "seed"
                        | "steps"
                        | "cfg"
                        | "stream"
                        | "ref_edge"
                        | "denoise"
                        | "mask_grow"
                        | "mask_invert"
                        | "mask_feather"
                ) {
                    serde_json::from_str(&text).map_err(|_| bad(format!("invalid {key}")))?
                } else {
                    Value::String(text)
                };
            }
        }
    } else {
        let Json(mut value) = Json::<Value>::from_request(req, &())
            .await
            .map_err(|e| ApiError(e.status(), e.body_text()))?;
        let fields = value
            .as_object_mut()
            .ok_or_else(|| bad("expected a JSON object"))?;
        for (key, dst) in [("canvas", &mut canvas), ("mask", &mut mask)] {
            if let Some(value) = fields.remove(key) {
                let bytes = data_uri(&value)?;
                edit::validate(&bytes).map_err(|e| bad(e.to_string()))?;
                *dst = Some(bytes);
            }
        }
        for key in ["image", "images", "ref", "refs"] {
            if let Some(input) = fields.remove(key) {
                if let Value::Array(values) = input {
                    for v in &values {
                        push_picture(&mut pictures, data_uri(v)?)?;
                    }
                } else {
                    push_picture(&mut pictures, data_uri(&input)?)?;
                }
            }
        }
        body = value;
    }
    // Masked image edits use image[0] as canvas unless an explicit canvas
    // is supplied. Later pictures keep their relative order as references.
    if canvas.is_none() && (mask.is_some() || body.get("denoise").is_some()) {
        if pictures.is_empty() {
            return Err(bad("a mask or denoise value requires a canvas or image"));
        }
        canvas = Some(pictures.remove(0));
    }
    if pictures.len() > edit::MAX_IMAGES {
        return Err(bad("at most four reference images"));
    }
    let input = if let Some(rgb) = canvas {
        let fields = body.as_object_mut().unwrap();
        let mut modifiers = canvas::Modifiers::default();
        if mask.is_some() {
            if let Some(v) = fields.remove("mask_invert") {
                modifiers.invert = v.as_bool().ok_or_else(|| bad("invalid mask_invert"))?;
            }
            for (key, dst) in [
                ("mask_grow", &mut modifiers.grow),
                ("mask_feather", &mut modifiers.feather),
            ] {
                if let Some(v) = fields.remove(key) {
                    *dst = v
                        .as_u64()
                        .filter(|n| *n <= 512)
                        .ok_or_else(|| bad(format!("{key} must be an integer in 0..512")))?
                        as u32;
                }
            }
        }
        Some(canvas::Input {
            rgb,
            mask,
            modifiers,
        })
    } else {
        None
    };
    if pictures.is_empty() && input.is_none() {
        return Err(bad("at least one reference image is required"));
    }
    respond(s, body, pictures, input).await
}

async fn respond(
    s: Shared,
    body: Value,
    pictures: Vec<Vec<u8>>,
    canvas: Option<canvas::Input>,
) -> ApiResult<Json<Value>> {
    let request = image_request(&s, body, canvas.is_some(), !pictures.is_empty())?;
    let image = s
        .submit(Some(request.image), pictures, canvas)
        .await?
        .ok_or_else(|| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "missing image".into()))?;
    let item = if request.url {
        let id = format!(
            "img_{:016x}",
            getrandom::u64().map_err(|_| ApiError(
                StatusCode::INTERNAL_SERVER_ERROR,
                "image ID unavailable".into()
            ))?
        );
        let mut store = s.images.lock().unwrap();
        while store.len() >= 8 {
            store.pop_front();
        }
        store.push_back((id.clone(), image.bytes.into()));
        json!({"url":format!("{}/v1/images/{id}/content",s.base)})
    } else {
        json!({"b64_json":STANDARD.encode(image.bytes)})
    };
    Ok(Json(
        json!({"created":SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs(),
        "data":[item],"output_format":"png","size":format!("{}x{}",image.width,image.height),"seed":request.seed}),
    ))
}

fn routes(service: Shared) -> Router {
    let stats = service.status.clone();
    Router::new()
        .route("/livez", get(live))
        .route("/readyz", get(ready))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/free", post(free))
        .route("/v1/models", get(list_models))
        .route("/v1/models/{id}", get(model))
        .route("/v1/images/generations", post(images))
        .route("/v1/images/{id}/content", get(content))
        .layer(DefaultBodyLimit::max(64 * 1024))
        .route(
            "/v1/images/edits",
            post(edits).layer(DefaultBodyLimit::max(32 << 20)),
        )
        .layer(axum::middleware::from_fn(
            move |request: axum::extract::Request, next: axum::middleware::Next| {
                stats.requests.fetch_add(1, Ordering::Relaxed);
                async move { next.run(request).await }
            },
        ))
        .with_state(service)
}

fn worker(
    mut rx: mpsc::Receiver<Job>,
    defaults: Vec<String>,
    status: Arc<Status>,
    startup: std::sync::mpsc::SyncSender<Result<String, String>>,
) {
    let mut session = match Session::open(true, &defaults) {
        Ok(s) => s,
        Err(e) => {
            let _ = startup.send(Err(e.to_string()));
            return;
        }
    };
    session.memory.refresh();
    status.update(&session);
    let model = session
        .dit_path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    if startup.send(Ok(model)).is_err() {
        return;
    }
    while let Some(job) = rx.blocking_recv() {
        if job.reply.is_closed() {
            continue;
        }
        status.active.store(true, Ordering::Relaxed);
        let result = match job.request {
            None => {
                session.memory.release();
                Ok(None)
            }
            Some(request) => {
                let count = session.tokenizer.encode(&request.prompt).len();
                if count == 0 || count > 512 {
                    Err(bad("expected 1..512 prompt tokens"))
                } else {
                    let mut profile=super::profile::Profile::new(Instant::now(),&session.memory,&request);
                    generate(
                        &mut session,
                        &request,
                        &mut profile,
                        &job.pictures,
                        job.canvas.as_ref(),
                        None,
                    )
                    .map(|image| {profile.finish(&session.memory); Some(image)})
                    .map_err(|e| {
                        eprintln!("render failed: {e}");
                        ApiError(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "render failed, see server log".into(),
                        )
                    })
                }
            }
        };
        if matches!(&result, Ok(Some(_))) {
            status.renders.fetch_add(1, Ordering::Relaxed);
        }
        status.update(&session);
        status.active.store(false, Ordering::Relaxed);
        let _ = job.reply.send(result);
    }
}

pub(super) fn run(args: Vec<String>) -> session::Result<()> {
    if args.iter().any(|v| {
        matches!(
            v.as_str(),
            "--out" | "--dump-latent" | "--preview-dir" | "--session" | "--forecast"
        )
    }) {
        return Err("daemon returns PNG in HTTP, local output flags, --session and --forecast are unavailable".into());
    }
    let option = |key: &str| -> session::Result<Option<String>> {
        match args.iter().position(|v| v == key) {
            Some(i) => Ok(Some(
                args.get(i + 1)
                    .filter(|s| !s.starts_with("--") && !s.is_empty())
                    .ok_or_else(|| format!("{key} needs a value"))?
                    .clone(),
            )),
            None => Ok(None),
        }
    };
    let address = match (option("--listen")?, option("--port")?) {
        (Some(_), Some(_)) => return Err("choose --listen or --port".into()),
        (Some(v), _) => v,
        (_, Some(port)) => format!("127.0.0.1:{}", port.parse::<u16>()?),
        _ => std::env::var("TELA_LISTEN").unwrap_or_else(|_| "127.0.0.1:8765".into()),
    };
    let addr = address.parse::<SocketAddr>()?;
    if addr.port() == 0 {
        return Err("port must be 1..65535".into());
    }
    let key = match (option("--api-key")?, option("--api-key-file")?) {
        (Some(_), Some(_)) => return Err("choose --api-key or --api-key-file".into()),
        (Some(k), _) => Some(k),
        (_, Some(path)) => Some(std::fs::read_to_string(path)?.trim().to_string()),
        _ => std::env::var("TELA_API_KEY").ok(),
    };
    if key.as_ref().is_some_and(|s| s.trim().is_empty()) {
        return Err("empty API key".into());
    }
    let queue = option("--max-queue")?
        .as_deref()
        .unwrap_or("4")
        .parse::<usize>()?;
    if !(1..=1024).contains(&queue) {
        return Err("--max-queue expects 1..1024".into());
    }
    let public = option("--public-url")?;
    if !addr.ip().is_loopback() && key.is_none() {
        eprintln!("WARNING: non-loopback listener without API key");
    }
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    let listener = rt.block_on(tokio::net::TcpListener::bind(addr))?;
    let local = listener.local_addr()?;
    let base = public
        .unwrap_or_else(|| format!("http://{local}"))
        .trim_end_matches('/')
        .to_string();
    let (tx, rx) = mpsc::channel(queue);
    let (startup, result) = std::sync::mpsc::sync_channel(1);
    let status = Arc::new(Status::default());
    let mut defaults = Vec::new();
    for name in [
        "--models",
        "--device",
        "--checkpoint",
        "--text-encoder",
        "--tokenizer",
        "--image-vae",
        "--vram-budget",
        "--size",
        "--width",
        "--height",
        "--blocks",
        "--te-layers",
        "--vae-layers",
        "--ram-budget",
        "--ref-edge",
        "--steps",
        "--solver",
        "--noise",
    ] {
        if let Some(v) = option(name)? {
            defaults.extend([name.to_owned(), v]);
        }
    }
    let options = Options::from_cli(&defaults, Some(512))?;
    let thread = std::thread::Builder::new()
        .name("tela-gpu".to_string())
        .stack_size(8 << 20)
        .spawn({
            let status = status.clone();
            let args = defaults;
            move || worker(rx, args, status, startup)
        })?;
    let model = result.recv()??;
    super::log(format!(
        "tela-image listening on {local} model={model} queue={queue}"
    ));
    let app = routes(Arc::new(Service {
        tx,
        status,
        model,
        base,
        key,
        images: Mutex::new(VecDeque::new()),
        defaults: options,
    }));
    rt.block_on(async {
        axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await
    })?;
    thread
        .join()
        .map_err(|_| "GPU worker stopped unexpectedly")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn service() -> Service {
        let (tx, _) = mpsc::channel(1);
        Service {
            tx,
            status: Arc::new(Status::default()),
            model: "h3.safetensors".into(),
            base: "http://127.0.0.1:8765".into(),
            images: Mutex::new(VecDeque::new()),
            key: None,
            defaults: Options::from_cli(&[], Some(512)).unwrap(),
        }
    }
    #[test]
    fn accepts_tela_image_requests() {
        let s = service();
        for model in ["tela", "default", "h3", "h3.safetensors"] {
            let req=image_request(&s,json!({"model":model,"prompt":"blue sky","size":"736x1024","seed":4294979641u64,"n":1,"response_format":"url","cfg":1.0}),false,false).ok().unwrap();
            assert_eq!(req.seed, 4294979641);
            assert_eq!(req.image.width, 736);
            assert!(req.url);
        }
        let req = image_request(
            &s,
            json!({"prompt":"cat","size":"128x128","width":1088,"height":1920,"seed":0}),
            false,
            false,
        )
        .ok()
        .unwrap();
        assert_eq!(req.image.width, 1088);
        assert_eq!(req.seed, 0);
        assert!(!req.url);
    }
    #[test]
    fn large_image_http_limits_follow_aligned_output_geometry() {
        let s = service();
        for size in ["2144x3808", "6112x2624", "4095x4096", "3072x5440"] {
            for (canvas, refs) in [(false,false),(false,true),(true,true)] {
                let req = image_request(&s, json!({"prompt":"sunrise", "size":size}), canvas, refs).unwrap();
                assert_eq!(req.image.width % 32,0);
            }
        }
        for size in ["4097x4096", "6145x256", "6144x6144"] {
            assert!(image_request(&s, json!({"prompt":"sunrise", "size":size}), true, false).is_err());
        }
    }
    #[test]
    fn http_defaults_and_overrides_stay_independent() {
        let mut s = service();
        s.defaults.seed = 11;
        s.defaults.ref_edge = 320;
        let a = image_request(
            &s,
            json!({"prompt":"photo","seed":7,"width":511,"height":256,"steps":4,"ref_edge":192}),
            false,
            true,
        )
        .unwrap();
        let b = image_request(&s, json!({"prompt":"other","seed":42}), false, false).unwrap();
        assert_eq!(
            (
                a.image.width,
                a.image.height,
                a.image.ref_edge,
                a.image.schedule.steps()
            ),
            (512, 256, 192, 4)
        );
        assert_eq!(
            (
                b.image.width,
                b.image.height,
                b.image.ref_edge,
                b.image.schedule.steps()
            ),
            (512, 512, 320, 6)
        );
        assert_eq!(b.image.noise, tela_core::noise::Noise::Gaussian(42));
        assert_eq!(s.defaults.seed, 11);
    }
    #[test]
    fn unsupported_requests_fail_before_rendering() {
        let s = service();
        for v in [
            json!({}),
            json!({"prompt":""}),
            json!({"prompt":"cat","n":2}),
            json!({"prompt":"cat","steps":0}),
            json!({"prompt":"cat","size":"123"}),
            json!({"prompt":"cat","size":"99999x256"}),
            json!({"prompt":"cat","seed":-1}),
            json!({"prompt":"cat","width":1}),
            json!({"prompt":"cat","out":"x.png"}),
            json!({"prompt":"cat","model":"other"}),
            json!({"prompt":"cat","forecast":1}),
        ] {
            assert!(image_request(&s, v, false, false).is_err());
        }
    }
}

#[cfg(test)]
mod route_tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::Request as HttpRequest;
    use tower::ServiceExt;

    async fn call(router: &Router, method: &str, path: &str, body: Value) -> (StatusCode, Vec<u8>) {
        let req = HttpRequest::builder()
            .method(method)
            .uri(path)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let response = router.clone().oneshot(req).await.unwrap();
        let status = response.status();
        (
            status,
            to_bytes(response.into_body(), 65536)
                .await
                .unwrap()
                .to_vec(),
        )
    }

    #[test]
    fn generation_and_release_routes_without_a_device() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (tx, mut rx) = mpsc::channel::<Job>(2);
            let app = routes(Arc::new(Service {
                tx,
                status: Arc::new(Status::default()),
                model: "h3.safetensors".into(),
                base: "http://localhost".into(),
                images: Mutex::new(VecDeque::new()),
                key: None,
                defaults: Options::from_cli(&[],Some(512)).unwrap(),
            }));
            let worker = tokio::spawn(async move {
                while let Some(job) = rx.recv().await {
                    if let Some(canvas)=job.canvas.as_ref(){
                        assert_eq!(canvas.rgb.last(),Some(&1));
                        assert_eq!(canvas.mask.as_ref().unwrap().last(),Some(&2));
                        assert_eq!(canvas.modifiers.grow,4);
                        assert_eq!(job.request.as_ref().unwrap().schedule.steps(),3);
                    }
                    if job.canvas.is_some() && !job.pictures.is_empty() {
                        let ids: Vec<u8> = job.pictures.iter().map(|p| *p.last().unwrap()).collect();
                        assert_eq!(ids, [3, 4, 5, 6]);
                    } else if !job.pictures.is_empty() {
                        assert_eq!(job.pictures.len(), 2);
                        assert_eq!(job.pictures[0].last(), Some(&1));
                        assert_eq!(job.pictures[1].last(), Some(&2));
                        assert_eq!(job.request.as_ref().unwrap().ref_edge,192);
                    }
                    let result = job.request.map(|_| Image {
                        width: 32,
                        height: 64,
                        bytes: vec![1, 2, 3],
                    });
                    let _ = job.reply.send(Ok(result));
                }
            });
            for uri in [
                "/health",
                "/livez",
                "/readyz",
                "/metrics",
                "/v1/models",
                "/v1/models/tela",
            ] {
                assert_eq!(call(&app, "GET", uri, Value::Null).await.0, StatusCode::OK);
            }
            let edit_route = "/v1/images/edits";
            let png = |v| [b"\x89PNG\r\n\x1a\n".as_slice(), &[v]].concat();
            let uri = |v| format!("data:image/png;base64,{}", STANDARD.encode(png(v)));
            for invalid in [json!({"prompt":"cat"}),json!({"prompt":"cat","image":"local.png"}),
                json!({"prompt":"cat","refs":[uri(1),uri(2)],"ref_edge":17}),
                json!({"prompt":"cat","image":[uri(1),uri(2),uri(3),uri(4),uri(5)]})] {
                assert_eq!(call(&app,"POST",edit_route,invalid).await.0,StatusCode::BAD_REQUEST);
            }
            for params in [
                json!({"image":uri(1),"mask":uri(2),"mask_grow":4,"denoise":0.75,"prompt":"grass"}),
                json!({"canvas":uri(1),"mask":uri(2),"mask_grow":4,"denoise":0.75,"prompt":"grass"}),
                json!({"image":[uri(1),uri(3),uri(4),uri(5),uri(6)],"mask":uri(2),
                       "mask_grow":4,"denoise":0.75,"prompt":"grass"}),
                json!({"canvas":uri(1),"image":[uri(3),uri(4),uri(5),uri(6)],"mask":uri(2),
                       "mask_grow":4,"denoise":0.75,"prompt":"grass"}),
            ] {
                assert_eq!(call(&app, "POST", edit_route, params).await.0, StatusCode::OK);
            }
            for invalid in [
                json!({"prompt":"paint","mask":uri(1)}),
                json!({"canvas":uri(1),"mask":"test.png","prompt":"chair"}),
                json!({"image":uri(1),"denoise":0,"prompt":"chair"}),
                json!({"canvas":uri(1),"image":[uri(2),uri(3),uri(4),uri(5),uri(6)],"prompt":"chair"}),
                json!({"image":[uri(1),uri(2),uri(3),uri(4),uri(5),uri(6)],"denoise":1,"prompt":"chair"}),
            ] {
                assert_eq!(call(&app, "POST", edit_route, invalid).await.0, StatusCode::BAD_REQUEST);
            }
            // The mask can arrive after all five files in a multipart upload.
            let mut form = Vec::new();
            for (field, id) in [("image",1), ("image",3), ("image",4), ("image",5), ("image",6), ("mask",2)] {
                form.extend(format!("--test\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"in.png\"\r\nContent-Type: image/png\r\n\r\n").bytes());
                form.extend(png(id));
                form.extend_from_slice(b"\r\n");
            }
            for (field, value) in [("prompt", "grass"), ("mask_grow", "4"), ("denoise", "0.75")] {
                form.extend(format!("--test\r\nContent-Disposition: form-data; name=\"{field}\"\r\n\r\n{value}\r\n").bytes());
            }
            form.extend_from_slice(b"--test--\r\n");
            let req = HttpRequest::builder().method("POST").uri(edit_route)
                .header("content-type", "multipart/form-data; boundary=test")
                .body(Body::from(form)).unwrap();
            assert_eq!(app.clone().oneshot(req).await.unwrap().status(), StatusCode::OK);
            let params=json!({"prompt":"cat","image":[uri(1),uri(2)],"ref_edge":192});
            assert_eq!(call(&app,"POST",edit_route,params).await.0,StatusCode::OK);
            let mut data=Vec::new();
            for i in [1,2] {
                data.extend_from_slice(b"--test\r\nContent-Disposition: form-data; name=\"image\"; filename=\"in.png\"\r\nContent-Type: image/png\r\n\r\n");
                data.extend(png(i));data.extend_from_slice(b"\r\n");
            }
            data.extend_from_slice(b"--test\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\ncat\r\n--test\r\nContent-Disposition: form-data; name=\"ref_edge\"\r\n\r\n192\r\n--test--\r\n");
            let req=HttpRequest::builder().method("POST").uri(edit_route)
                .header("content-type","multipart/form-data; boundary=test").body(Body::from(data)).unwrap();
            assert_eq!(app.clone().oneshot(req).await.unwrap().status(),StatusCode::OK);
            let endpoint = "/v1/images/generations";
            let (code, bytes) =
                call(&app, "POST", endpoint, json!({"prompt":"a cat","seed":42})).await;
            assert_eq!(code, StatusCode::OK);
            let encoded: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(encoded["data"][0]["b64_json"], "AQID");
            assert_eq!(encoded["seed"], 42);
            let (_, bytes) = call(
                &app,
                "POST",
                endpoint,
                json!({"prompt":"a cat","response_format":"url"}),
            )
            .await;
            let response: Value = serde_json::from_slice(&bytes).unwrap();
            let uri = response["data"][0]["url"]
                .as_str()
                .unwrap()
                .strip_prefix("http://localhost")
                .unwrap();
            assert_eq!(call(&app, "GET", uri, Value::Null).await.1, [1, 2, 3]);
            assert_eq!(
                call(&app, "POST", "/free", json!({})).await.0,
                StatusCode::OK
            );
            assert_eq!(
                call(&app, "GET", uri, Value::Null).await.0,
                StatusCode::NOT_FOUND
            );
            drop(app);
            worker.await.unwrap();
        });
    }
}

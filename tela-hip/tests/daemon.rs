//! Run a dedicated, local GPU daemon with the same model variables as tela-image.
//! `cargo test --release --locked --test daemon -- --ignored --nocapture --test-threads=1`
// Keep the package library linked so its HIP runtime dependency accompanies
// the kernel objects supplied by build.rs, even for this HTTP-only test.
use axum::body::Bytes;
use base64::{engine::general_purpose::STANDARD, Engine};
use http_body_util::{BodyExt, Full};
use hyper::{client::conn::http1, Request};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::{
    net::SocketAddr,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use tela_hip as _;
use tokio::net::TcpStream;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
// Both tests start a full model server. Keep only one alive even if the
// default test runner schedules the two ignored cases concurrently.
static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());
struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
async fn send(addr: SocketAddr, path: &str, body: Option<Value>) -> Result<(u16, Bytes)> {
    let stream = TcpStream::connect(addr).await?;
    let (mut tx, connection) = http1::handshake(TokioIo::new(stream)).await?;
    tokio::spawn(async move {
        let _ = connection.await;
    });
    let method = if body.is_some() { "POST" } else { "GET" };
    let payload = body.map_or(Vec::new(), |v| v.to_string().into_bytes());
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("host", addr.to_string())
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(payload)))?;
    let res = tx.send_request(req).await?;
    Ok((
        res.status().as_u16(),
        res.into_body().collect().await?.to_bytes(),
    ))
}
async fn call(addr: SocketAddr, path: &str, body: Option<Value>) -> Result<Value> {
    let (code, bytes) = send(addr, path, body).await?;
    if code != 200 {
        return Err(format!(
            "{path} returned {code}: {}",
            String::from_utf8_lossy(&bytes)
        )
        .into());
    }
    Ok(serde_json::from_slice(&bytes)?)
}
async fn start_server() -> Result<(Server, SocketAddr)> {
    let addr = std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?;
    let mut server = Server(
        Command::new(env!("CARGO_BIN_EXE_tela-image"))
            .args([
                "serve",
                "--listen",
                &addr.to_string(),
                "--ram-budget",
                "2gb",
                "--size",
                "512",
            ])
            .env_remove("TELA_API_KEY")
            .env_remove("TELA_PROMPT_CACHE_DIR")
            .stdin(Stdio::null())
            .spawn()?,
    );
    let started = Instant::now();
    loop {
        if let Some(status) = server.0.try_wait()? {
            return Err(format!("daemon stopped: {status}").into());
        }
        if let Ok(v) = call(addr, "/readyz", None).await {
            if v["ready"] == true {
                break;
            }
        }
        if started.elapsed() > Duration::from_secs(90) {
            return Err("readiness timeout".into());
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
    Ok((server, addr))
}
async fn run() -> Result<()> {
    let (_server, addr) = start_server().await?;
    assert_eq!(call(addr, "/livez", None).await?["alive"], true);
    let model = call(addr, "/v1/models", None).await?["data"][0]["id"].clone();
    assert_eq!(model, call(addr, "/v1/models/tela", None).await?["id"]);
    let path = "/v1/images/generations";
    let mut body =
        json!({"model":model,"prompt":"two cats on a cat tree","size":"bad","seed":12345});
    assert_eq!(send(addr, path, Some(body.clone())).await?.0, 400);
    body["size"] = json!("512x512");
    let req = tokio::spawn(async move { call(addr, path, Some(body)).await });
    let mut busy = false;
    while !req.is_finished() {
        busy |= tokio::time::timeout(Duration::from_secs(5), call(addr, "/health", None)).await??
            ["jobs_in_progress"]
            == 1;
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    let first = req.await??;
    assert!(busy);
    assert_eq!(first["size"], "512x512");
    let png = STANDARD.decode(first["data"][0]["b64_json"].as_str().unwrap())?;
    assert_eq!(image::load_from_memory(&png)?.width(), 512);
    let url = call(
        addr,
        path,
        Some(json!({"prompt":"two cats on a cat tree","seed":12345,"response_format":"url"})),
    )
    .await?;
    let uri = url["data"][0]["url"]
        .as_str()
        .unwrap()
        .parse::<hyper::Uri>()?;
    let (code, second) = send(addr, uri.path(), None).await?;
    assert_eq!(code, 200);
    assert_eq!(png.as_slice(), second.as_ref(), "PNG mismatch");
    let route = "/v1/images/edits";
    let mut edit = json!({"image":format!("data:image/png;base64,{}",STANDARD.encode(&png)),"prompt":"Change the sofa in Picture 1 to green velvet", "ref_edge":192, "seed":12345});
    let mut results = Vec::new();
    for (i, seed) in [12345, 12346, 12345, 12345].into_iter().enumerate() {
        if i == 3 {
            edit["prompt"] = json!("Change the background of Picture 1 to a garden");
        }
        edit["seed"] = json!(seed);
        let start = Instant::now();
        let result = call(addr, route, Some(edit.clone())).await?;
        let png = STANDARD.decode(result["data"][0]["b64_json"].as_str().unwrap())?;
        results.push(sha2_digest(&png));
        let stats = call(addr, "/health", None).await?["residency"].clone();
        eprintln!("edit {} {seed} {:.2?} {stats}", i + 1, start.elapsed());
        assert_eq!(stats["reference_hits"], i);
        assert_eq!(stats["reference_misses"], 1);
        assert_eq!(stats["edit_condition_hits"], i.min(2));
        assert_eq!(stats["edit_condition_misses"], if i == 3 { 2 } else { 1 });
        assert!(
            stats["host_resident_bytes"].as_u64().unwrap()
                <= stats["host_effective_bytes"].as_u64().unwrap()
        );
    }
    assert_eq!(results[0], results[2]);
    assert_ne!(results[0], results[1]);
    assert_ne!(results[0], results[3]);
    let cleared = call(addr, "/free", Some(json!({}))).await?["residency"].clone();
    for key in [
        "host_resident_bytes",
        "dit_vram_bytes",
        "reference_bytes",
        "edit_condition_bytes",
    ] {
        assert_eq!(cleared[key], 0);
    }
    assert_eq!(cleared["vae_resident"], false);
    assert_eq!(send(addr, uri.path(), None).await?.0, 404);
    Ok(())
}
fn sha2_digest(bytes: &[u8]) -> [u8; 32] {
    use sha2::Digest;
    sha2::Sha256::digest(bytes).into()
}
#[test]
#[ignore = "requires an idle target GPU, four model variables and 2 GiB cache headroom"]
fn daemon_generation_edit_and_cache() -> Result<()> {
    let _gpu = GPU.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async { tokio::time::timeout(Duration::from_secs(1200), run()).await? })
}

fn as_data_uri(image: &image::RgbImage) -> Result<String> {
    let mut png = std::io::Cursor::new(Vec::new());
    image.write_to(&mut png, image::ImageFormat::Png)?;
    Ok(format!(
        "data:image/png;base64,{}",
        STANDARD.encode(png.into_inner())
    ))
}
async fn inpaint_run() -> Result<()> {
    let (_server, addr) = start_server().await?;
    let base=call(addr,"/v1/images/generations",Some(json!({"prompt":"a tabby cat resting on a plain grey sofa in a living room","seed":12345,"size":"512x512"}))).await?;
    let source =
        image::load_from_memory(&STANDARD.decode(base["data"][0]["b64_json"].as_str().unwrap())?)?
            .into_rgb8();
    let raw = as_data_uri(&source)?;
    for case in ["black", "right", "inverted", "gray"] {
        let mask = image::RgbImage::from_fn(512, 512, |x, _| {
            let a = match case {
                "black" => 0,
                "gray" if (192..320).contains(&x) => 128,
                _ if x >= 256 => 255,
                _ => 0,
            };
            image::Rgb([a; 3])
        });
        let payload = json!({"image":raw,"mask":as_data_uri(&mask)?,"mask_invert":case=="inverted",
            "prompt":"A tabby cat on a red velvet sofa in a living room","seed":12345,"size":"512x512","denoise":0.75,"diff_diffusion":"auto"});
        let started = Instant::now();
        let result = call(addr, "/v1/images/edits", Some(payload)).await?;
        let output = image::load_from_memory(
            &STANDARD.decode(result["data"][0]["b64_json"].as_str().unwrap())?,
        )?
        .into_rgb8();
        assert_eq!(source.dimensions(), output.dimensions());
        let mut changed = 0;
        for (x, y, m) in mask.enumerate_pixels() {
            let locked = if case == "inverted" {
                m[0] == 255
            } else {
                m[0] == 0
            };
            if source.get_pixel(x, y) != output.get_pixel(x, y) {
                assert!(!locked, "{case}: protected pixel ({x},{y}) was modified");
                changed += 1;
            }
        }
        assert_eq!(changed > 0, case != "black");
        let stats = call(addr, "/health", None).await?["residency"].clone();
        eprintln!(
            "case={case} changed={changed} protected_diff=0 canvas_hits={} elapsed={:.2?}",
            stats["canvas_hits"],
            started.elapsed()
        );
        if case == "gray" {
            assert_eq!(stats["canvas_hits"], 2);
            assert_eq!(stats["canvas_bytes"], 24 * 32 * 32 * 4);
        }
    }
    // The same plain prompt uses the same HIP text condition with and without
    // a canvas. Only a visual reference changes the Qwen input sequence.
    let before = call(addr, "/health", None).await?["residency"].clone();
    let plain = call(addr, "/v1/images/generations", Some(json!({
        "prompt":"A tabby cat on a red velvet sofa in a living room", "seed":12345, "size":"512x512"
    }))).await?;
    assert_eq!(plain["size"], "512x512");
    let after = call(addr, "/health", None).await?["residency"].clone();
    assert_eq!(after["prompt_hits"], before["prompt_hits"].as_u64().unwrap() + 1);
    assert_eq!(after["text_file_read_bytes"], before["text_file_read_bytes"]);
    let stats = call(addr, "/free", Some(json!({}))).await?;
    assert_eq!(stats["residency"]["canvas_bytes"], 0);
    Ok(())
}

#[test]
#[ignore = "requires the target GPU and the H3 image encoder and decoder"]
fn canvas_preserves_protected_rgb() -> Result<()> {
    let _gpu = GPU.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(async { tokio::time::timeout(Duration::from_secs(1200), inpaint_run()).await? })
}

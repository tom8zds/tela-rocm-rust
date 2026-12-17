//! Minimal reader for the `safetensors` format.
//!
//! Layout: `[u64 LE header length][JSON header][tensor data]`, where the header maps
//! tensor names to `{dtype, shape, data_offsets}` and data offsets are relative to the
//! end of the header. This is deliberately hand-written and dependency-light: the port
//! needs exactly this much (tela checkpoints are plain safetensors), and it keeps the
//! parsing rules visible instead of buried in a crate.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I32,
    I64,
    /// float8_e4m3fn, used by the W4A8 per-group scales (read as raw bytes).
    F8E4M3,
}

impl Dtype {
    pub fn parse(s: &str) -> Result<Self, SafetensorsError> {
        Ok(match s {
            "F32" => Dtype::F32,
            "F16" => Dtype::F16,
            "BF16" => Dtype::BF16,
            "I8" => Dtype::I8,
            "U8" => Dtype::U8,
            "I32" => Dtype::I32,
            "I64" => Dtype::I64,
            "F8_E4M3" => Dtype::F8E4M3,
            other => return Err(SafetensorsError::UnsupportedDtype(other.to_string())),
        })
    }

    pub fn size(self) -> usize {
        match self {
            Dtype::F32 | Dtype::I32 => 4,
            Dtype::F16 | Dtype::BF16 => 2,
            Dtype::I8 | Dtype::U8 | Dtype::F8E4M3 => 1,
            Dtype::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

impl TensorMeta {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// IEEE half -> f32 (handles subnormals, inf and NaN).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal: renormalise.
            let mut e = -1i32;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            let m = m & 0x3ff;
            let exp32 = (127 - 15 + e + 1) as u32;
            (sign << 31) | (exp32 << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        let exp32 = (exp - 15 + 127) as u32;
        (sign << 31) | (exp32 << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// bfloat16 -> f32 (bf16 is the top 16 bits of an f32).
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Interpret raw tensor bytes as f32, widening F16/BF16 when needed.
fn widen_to_f32(dtype: Dtype, raw: &[u8]) -> Option<Vec<f32>> {
    match dtype {
        Dtype::F32 => Some(
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        Dtype::F16 => Some(
            raw.chunks_exact(2)
                .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
        ),
        Dtype::BF16 => Some(
            raw.chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
        ),
        _ => None,
    }
}

#[derive(Debug)]
pub enum SafetensorsError {
    Io(std::io::Error),
    Json(serde_json::Error),
    BadHeader(String),
    Missing(String),
    UnsupportedDtype(String),
    ShapeMismatch { name: String, expected: Vec<usize>, got: Vec<usize> },
}

impl std::fmt::Display for SafetensorsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SafetensorsError::Io(e) => write!(f, "io error: {e}"),
            SafetensorsError::Json(e) => write!(f, "header json error: {e}"),
            SafetensorsError::BadHeader(m) => write!(f, "bad header: {m}"),
            SafetensorsError::Missing(n) => write!(f, "tensor not found: {n}"),
            SafetensorsError::UnsupportedDtype(d) => write!(f, "unsupported dtype: {d}"),
            SafetensorsError::ShapeMismatch { name, expected, got } => {
                write!(f, "shape mismatch for {name}: expected {expected:?}, got {got:?}")
            }
        }
    }
}

impl std::error::Error for SafetensorsError {}

impl From<std::io::Error> for SafetensorsError {
    fn from(e: std::io::Error) -> Self {
        SafetensorsError::Io(e)
    }
}

impl From<serde_json::Error> for SafetensorsError {
    fn from(e: serde_json::Error) -> Self {
        SafetensorsError::Json(e)
    }
}

pub struct SafeTensors {
    data: Vec<u8>,
    index: HashMap<String, TensorMeta>,
}

/// Parse the `[u64 len][json]` header out of a byte slice.
///
/// Shared by the owned (`SafeTensors`) and memory-mapped (`MappedSafeTensors`) readers.
fn parse_header(data: &[u8]) -> Result<(HashMap<String, TensorMeta>, usize), SafetensorsError> {
    if data.len() < 8 {
        return Err(SafetensorsError::BadHeader("file shorter than 8 bytes".into()));
    }
    let header_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(header_len)
        .ok_or_else(|| SafetensorsError::BadHeader("header length overflow".into()))?;
    if header_end > data.len() {
        return Err(SafetensorsError::BadHeader(format!(
            "header length {header_len} exceeds file size {}",
            data.len()
        )));
    }
    let header: Value = serde_json::from_slice(&data[8..header_end])?;
    let obj = header
        .as_object()
        .ok_or_else(|| SafetensorsError::BadHeader("header is not a JSON object".into()))?;

    let mut index = HashMap::new();
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = meta
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| SafetensorsError::BadHeader(format!("{name}: missing dtype")))?;
        let shape = meta
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| SafetensorsError::BadHeader(format!("{name}: missing shape")))?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect::<Vec<_>>();
        let offsets = meta
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| SafetensorsError::BadHeader(format!("{name}: missing data_offsets")))?;
        if offsets.len() != 2 {
            return Err(SafetensorsError::BadHeader(format!("{name}: data_offsets needs 2 entries")));
        }
        let start = offsets[0].as_u64().unwrap_or(0) as usize;
        let end = offsets[1].as_u64().unwrap_or(0) as usize;
        if end < start || header_end + end > data.len() {
            return Err(SafetensorsError::BadHeader(format!(
                "{name}: data_offsets [{start},{end}] outside payload"
            )));
        }
        index.insert(
            name.clone(),
            TensorMeta { dtype: Dtype::parse(dtype)?, shape, start, end },
        );
    }
    Ok((index, header_end))
}

impl SafeTensors {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, SafetensorsError> {
        let data = std::fs::read(path)?;
        Self::from_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self, SafetensorsError> {
        let (index, _base) = parse_header(&data)?;
        Ok(Self { data, index })
    }

    fn payload(&self) -> usize {
        let header_len = u64::from_le_bytes(self.data[0..8].try_into().unwrap()) as usize;
        8 + header_len
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta, SafetensorsError> {
        self.index
            .get(name)
            .ok_or_else(|| SafetensorsError::Missing(name.to_string()))
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }


    /// Borrow the safetensors `__metadata__` object, if present.
    pub fn metadata(&self) -> Result<Option<Value>, SafetensorsError> {
        let header_len = u64::from_le_bytes(self.data[0..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&self.data[8..8 + header_len])?;
        Ok(header
            .as_object()
            .and_then(|m| m.get("__metadata__"))
            .cloned())
    }

    /// Borrow a tensor's raw bytes (any dtype).
    pub fn bytes(&self, name: &str) -> Result<&[u8], SafetensorsError> {
        self.raw(name)
    }

    fn raw(&self, name: &str) -> Result<&[u8], SafetensorsError> {
        let m = self.meta(name)?;
        let base = self.payload();
        Ok(&self.data[base + m.start..base + m.end])
    }

    pub fn f32(&self, name: &str) -> Result<Vec<f32>, SafetensorsError> {
        let m = self.meta(name)?;
        if m.dtype != Dtype::F32 {
            return Err(SafetensorsError::BadHeader(format!(
                "{name}: expected F32, found {:?}",
                m.dtype
            )));
        }
        let raw = self.raw(name)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }
    /// Load any float tensor as f32, widening F16 / BF16 in place.
    pub fn f32_any(&self, name: &str) -> Result<Vec<f32>, SafetensorsError> {
        let m = self.meta(name)?;
        let raw = self.raw(name)?;
        widen_to_f32(m.dtype, raw).ok_or_else(|| {
            SafetensorsError::BadHeader(format!("{name}: {:?} is not a float dtype", m.dtype))
        })
    }

    pub fn i8(&self, name: &str) -> Result<Vec<i8>, SafetensorsError> {
        let m = self.meta(name)?;
        if m.dtype != Dtype::I8 {
            return Err(SafetensorsError::BadHeader(format!(
                "{name}: expected I8, found {:?}",
                m.dtype
            )));
        }
        Ok(self.raw(name)?.iter().map(|&b| b as i8).collect())
    }

    pub fn i32(&self, name: &str) -> Result<Vec<i32>, SafetensorsError> {
        let m = self.meta(name)?;
        if m.dtype != Dtype::I32 {
            return Err(SafetensorsError::BadHeader(format!(
                "{name}: expected I32, found {:?}",
                m.dtype
            )));
        }
        let raw = self.raw(name)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Shape-checked f32 load, for weight tensors whose rank we care about.
    pub fn f32_shaped(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, SafetensorsError> {
        let m = self.meta(name)?;
        if m.shape != shape {
            return Err(SafetensorsError::ShapeMismatch {
                name: name.to_string(),
                expected: shape.to_vec(),
                got: m.shape.clone(),
            });
        }
        self.f32(name)
    }
}

/// Read-only memory map of a safetensors file.
///
/// This is the "host RAM is the weight tier" primitive: a 20 GiB checkpoint is mapped, not
/// loaded, and callers take `&[u8]` slices of individual tensors. Pages fault in on first
/// touch, so the OS page cache decides what actually sits in RAM, and a per-block loader
/// can walk blocks 0..49 without ever holding the whole file in a `Vec`.
pub struct MappedSafeTensors {
    // Kept alive so the mapping stays valid for the lifetime of the struct.
    _file: std::fs::File,
    map: memmap2::Mmap,
    index: HashMap<String, TensorMeta>,
    base: usize,
}

impl MappedSafeTensors {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, SafetensorsError> {
        let file = std::fs::File::open(path)?;
        // SAFETY: the file is opened read-only and nothing here or in the API mutates it.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let (index, base) = parse_header(&map)?;
        Ok(Self { _file: file, map, index, base })
    }

    /// Read optional export metadata from this same mapping without
    /// reopening the path or retaining strings for unrelated checkpoints.
    pub fn metadata(&self) -> Result<Option<Value>, SafetensorsError> {
        let mut header: Value = serde_json::from_slice(&self.map[8..self.base])?;
        Ok(header.as_object_mut().and_then(|m| m.remove("__metadata__")))
    }

    /// Read a tensor's payload into `buf` with a positioned file read.
    ///
    /// Unlike a slice of the mapping this does not leave the pages resident in the working
    /// set, which matters when a 19.5 GiB checkpoint is streamed block by block.
    pub fn read_bytes_into(&self, name: &str, buf: &mut [u8]) -> Result<usize, SafetensorsError> {
        let meta = self
            .index
            .get(name)
            .ok_or_else(|| SafetensorsError::Missing(name.to_string()))?;
        let len = meta.end - meta.start;
        if buf.len() < len {
            return Err(SafetensorsError::BadHeader(format!(
                "{name}: buffer is {} bytes, tensor is {len}",
                buf.len()
            )));
        }
        let mut file = &self._file;
        use std::io::{Read, Seek, SeekFrom};
        file.seek(SeekFrom::Start(self.base as u64 + meta.start as u64))?;
        file.read_exact(&mut buf[..len])?;
        Ok(len)
    }

    pub fn tensor_count(&self) -> usize {
        self.index.len()
    }

    /// Total size of all tensor payloads, in bytes.
    pub fn payload_bytes(&self) -> u64 {
        self.index.values().map(|m| (m.end - m.start) as u64).sum()
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.index.keys()
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta, SafetensorsError> {
        self.index
            .get(name)
            .ok_or_else(|| SafetensorsError::Missing(name.to_string()))
    }

    /// Borrow a tensor's raw bytes straight out of the mapping (no copy).
    pub fn bytes(&self, name: &str) -> Result<&[u8], SafetensorsError> {
        let m = self.meta(name)?;
        Ok(&self.map[self.base + m.start..self.base + m.end])
    }

    /// Whether the file carries a tensor with this name.
    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Borrow a checked, contiguous group of tensors. Offsets use the same
    /// payload-relative units as TensorMeta, never absolute file offsets.
    pub fn payload_range(&self, range: std::ops::Range<usize>) -> Result<&[u8], SafetensorsError> {
        self.map[self.base..].get(range).ok_or_else(|| {
            SafetensorsError::BadHeader("invalid mapped payload range".into())
        })
    }

    /// Absolute `(offset, length)` of a tensor inside the file, for out-of-band readers
    /// that want their own handle (prefetch threads, positioned I/O).
    pub fn raw_range(&self, name: &str) -> Result<(usize, usize), SafetensorsError> {
        let m = self.meta(name)?;
        Ok((self.base + m.start, m.end - m.start))
    }

    /// Decode a prefetched tensor with the same type and widening as the mapping.
    pub fn f32_from_bytes(&self, name: &str, raw: &[u8]) -> Result<Vec<f32>, SafetensorsError> {
        let m = self.meta(name)?;
        if raw.len() != m.end - m.start {
            return Err(SafetensorsError::BadHeader(format!("{name}: wrong prefetched length")));
        }
        widen_to_f32(m.dtype, raw).ok_or_else(|| {
            SafetensorsError::BadHeader(format!("{name}: {:?} is not a float dtype", m.dtype))
        })
    }

    /// Borrow an `I8` tensor as `&[i8]`.
    pub fn i8(&self, name: &str) -> Result<&[i8], SafetensorsError> {
        let m = self.meta(name)?;
        if m.dtype != Dtype::I8 {
            return Err(SafetensorsError::BadHeader(format!(
                "{name}: expected I8, found {:?}",
                m.dtype
            )));
        }
        let raw = self.bytes(name)?;
        // SAFETY: i8 and u8 have identical layout; the slice length is unchanged.
        Ok(unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const i8, raw.len()) })
    }

    /// Copy an `F32` tensor out (the mapping gives no alignment guarantee for f32).
    pub fn f32(&self, name: &str) -> Result<Vec<f32>, SafetensorsError> {
        let m = self.meta(name)?;
        if m.dtype != Dtype::F32 {
            return Err(SafetensorsError::BadHeader(format!(
                "{name}: expected F32, found {:?}",
                m.dtype
            )));
        }
        let raw = self.bytes(name)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Load any float tensor as f32 from the mapping, widening F16 / BF16.
    pub fn f32_any(&self, name: &str) -> Result<Vec<f32>, SafetensorsError> {
        let m = self.meta(name)?;
        let raw = self.bytes(name)?;
        widen_to_f32(m.dtype, raw).ok_or_else(|| {
            SafetensorsError::BadHeader(format!("{name}: {:?} is not a float dtype", m.dtype))
        })
    }

    /// Copy the first `rows` rows of a 2-D `I8` tensor (row-major), i.e. a byte-range read.
    ///
    /// This is how a streaming loader pulls one block's weight without touching the rest.
    pub fn i8_rows(&self, name: &str, rows: usize) -> Result<Vec<i8>, SafetensorsError> {
        let m = self.meta(name)?;
        if m.dtype != Dtype::I8 || m.shape.len() != 2 {
            return Err(SafetensorsError::BadHeader(format!(
                "{name}: expected a 2-D I8 tensor"
            )));
        }
        let (n, k) = (m.shape[0], m.shape[1]);
        let take = rows.min(n);
        let raw = self.bytes(name)?;
        Ok(raw[..take * k].iter().map(|&b| b as i8).collect())
    }
}







//! GGUF v3 reader: metadata, tensor table and zero-copy tensor data over memory maps.
//! Reference: tools/gguf_dump.py (and ggml's gguf.cpp). Everything is little-endian.
//! A split model (`name-00001-of-0000N.gguf`) opens as one: the first file carries the metadata, every file
//! contributes tensors, and each tensor remembers which file (map) its bytes are in.

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use std::{collections::BTreeMap, fs::File, path::Path};

/// ggml tensor types Inkcpp needs to know about (ids from ggml.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GType {
    F32,
    F16,
    Q4_0,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    IQ4_NL,
    IQ4_XS,
    BF16,
    NVFP4,
    Other(u32),
}

impl GType {
    fn from_id(id: u32) -> Self {
        match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            20 => Self::IQ4_NL,
            23 => Self::IQ4_XS,
            30 => Self::BF16,
            40 => Self::NVFP4,
            x => Self::Other(x),
        }
    }

    /// (elements per block, bytes per block)
    pub fn block(self) -> Option<(u64, u64)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18), // f16 scale + 16 bytes of nibbles
            Self::Q8_0 => (32, 34), // f16 scale + 32 x i8
            // k-quants: 256-value super-blocks (ggml-common.h block_q4_K / q5_K / q6_K)
            Self::Q4_K => (256, 144), // f16 d, f16 dmin, 12 bytes of 6-bit scales/mins, 128 bytes of nibbles
            Self::Q5_K => (256, 176), // as Q4_K + 32 bytes of high bits
            Self::Q6_K => (256, 210), // 128 low nibbles, 64 high 2-bit, 16 i8 scales, f16 d
            Self::IQ4_NL => (32, 18), // f16 scale + 16 bytes of 4-bit indices into the non-linear table
            Self::IQ4_XS => (256, 136), // f16 d, u16 scales_h, 4 bytes scales_l, 128 bytes of table indices
            // NVFP4: 64 values = 4 sub-blocks of 16, one UE4M3 scale byte each + 32 bytes of E2M1 nibbles
            Self::NVFP4 => (64, 36),
            Self::Other(_) => return None,
        })
    }

    pub fn name(self) -> String {
        match self {
            Self::Other(x) => format!("type{x}"),
            t => format!("{t:?}"),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64,
            Value::U16(v) => v as u64,
            Value::U32(v) => v as u64,
            Value::U64(v) => v,
            Value::I8(v) if v >= 0 => v as u64,
            Value::I16(v) if v >= 0 => v as u64,
            Value::I32(v) if v >= 0 => v as u64,
            Value::I64(v) if v >= 0 => v as u64,
            _ => return None,
        })
    }
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Value::F32(v) => Some(v),
            Value::F64(v) => Some(v as f32),
            _ => self.as_u64().map(|v| v as f32),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Value::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        if let Value::Arr(a) = self {
            Some(a)
        } else {
            None
        }
    }
    fn short(&self) -> String {
        match self {
            Value::Str(s) if s.len() > 120 => format!("<{} chars>", s.len()),
            Value::Str(s) => format!("{s:?}"),
            Value::Arr(a) if a.len() > 32 => format!("[{} items]", a.len()),
            Value::Arr(a) => format!("[{}]", a.iter().map(|v| v.short()).collect::<Vec<_>>().join(", ")),
            Value::F32(v) => format!("{v}"),
            Value::F64(v) => format!("{v}"),
            Value::Bool(v) => format!("{v}"),
            v => v.as_u64().map(|x| x.to_string()).unwrap_or_else(|| format!("{v:?}")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: ne[0] is the contiguous (row) dimension
    pub shape: Vec<u64>,
    pub ty: GType,
    /// which file of a split model holds the bytes (index into `Gguf::files`)
    pub file: usize,
    /// absolute offset in that file
    pub offset: u64,
    pub n_bytes: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.shape.iter().product()
    }
}

pub struct Gguf {
    pub version: u32,
    pub meta: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    by_name: BTreeMap<String, usize>,
    maps: Vec<Mmap>,
    /// every file of the model, in split order
    pub files: Vec<std::path::PathBuf>,
    pub path: std::path::PathBuf,
}

/// `x-00001-of-00003.gguf` -> the paths of all its parts; any other name -> just itself.
fn split_parts(path: &Path) -> Vec<std::path::PathBuf> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let Some(stem) = name.strip_suffix(".gguf") else { return vec![path.to_path_buf()] };
    let parts: Vec<&str> = stem.rsplitn(3, '-').collect(); // ["0000N", "of", "x-00001"]
    if parts.len() == 3 && parts[1] == "of" {
        if let (Ok(n), Some((base, first))) = (parts[0].parse::<usize>(), parts[2].rsplit_once('-')) {
            if first.len() == 5 && n >= 1 {
                let w = parts[0].len();
                return (1..=n)
                    .map(|i| path.with_file_name(format!("{base}-{i:05}-of-{n:0w$}.gguf")))
                    .collect();
            }
        }
    }
    vec![path.to_path_buf()]
}

struct Part {
    meta: BTreeMap<String, Value>,
    version: u32,
    tensors: Vec<TensorInfo>,
    map: Mmap,
}

struct Cursor<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(self.p + n <= self.b.len(), "unexpected end of GGUF header at byte {}", self.p);
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.take(1)?[0]),
            1 => Value::I8(self.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2)?.try_into()?)),
            3 => Value::I16(i16::from_le_bytes(self.take(2)?.try_into()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_le_bytes(self.take(4)?.try_into()?)),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let et = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(et)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into()?)),
            t => bail!("unknown GGUF value type {t}"),
        })
    }
}

impl Gguf {
    /// Open a model: a single GGUF, or every part of a split one (pass any part's path... the first is expected).
    pub fn open(path: &Path) -> Result<Self> {
        let files = split_parts(path);
        let mut parts = Vec::with_capacity(files.len());
        for (i, f) in files.iter().enumerate() {
            parts.push(Self::open_part(f, i)?);
        }
        let mut meta = BTreeMap::new();
        let mut tensors = Vec::new();
        let mut maps = Vec::with_capacity(parts.len());
        let version = parts[0].version;
        for (i, p) in parts.into_iter().enumerate() {
            if i == 0 {
                meta = p.meta;
            }
            tensors.extend(p.tensors);
            maps.push(p.map);
        }
        if let Some(n) = meta.get("split.tensors.count").and_then(Value::as_u64) {
            ensure!(n as usize == tensors.len(), "split model lists {n} tensors, its {} files hold {}", files.len(), tensors.len());
        }
        let by_name = tensors.iter().enumerate().map(|(i, t)| (t.name.clone(), i)).collect();
        Ok(Self { version, meta, tensors, by_name, maps, files, path: path.to_path_buf() })
    }

    fn open_part(path: &Path, file: usize) -> Result<Part> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: the model files are not modified while Inkcpp runs.
        let map = unsafe { Mmap::map(&f)? };
        let mut c = Cursor { b: &map, p: 0 };
        ensure!(c.take(4)? == b"GGUF", "{}: not a GGUF file", path.display());
        let version = c.u32()?;
        ensure!(version == 3, "GGUF version {version} (expected 3)");
        let n_tensors = c.u64()? as usize;
        let n_kv = c.u64()? as usize;
        let mut meta = BTreeMap::new();
        for _ in 0..n_kv {
            let k = c.string()?;
            let ty = c.u32()?;
            meta.insert(k, c.value(ty)?);
        }
        let mut raw = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let nd = c.u32()? as usize;
            let shape = (0..nd).map(|_| c.u64()).collect::<Result<Vec<_>>>()?;
            let ty = GType::from_id(c.u32()?);
            let off = c.u64()?;
            raw.push((name, shape, ty, off));
        }
        let align = meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32);
        let data = (c.p as u64).div_ceil(align) * align;
        let mut tensors = Vec::with_capacity(n_tensors);
        for (name, shape, ty, off) in raw {
            let n: u64 = shape.iter().product();
            let n_bytes = match ty.block() {
                Some((be, bb)) => {
                    ensure!(n % be == 0, "{name}: {n} elements is not a multiple of the {be}-element block");
                    n / be * bb
                }
                None => 0,
            };
            let offset = data + off;
            ensure!(offset + n_bytes <= map.len() as u64, "{name} runs past the end of {}", path.display());
            tensors.push(TensorInfo { name, shape, ty, file, offset, n_bytes });
        }
        Ok(Part { meta, version, tensors, map })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name.get(name).map(|&i| &self.tensors[i])
    }

    /// The tensor's bytes, zero-copy from the memory map.
    pub fn data(&self, t: &TensorInfo) -> &[u8] {
        &self.maps[t.file][t.offset as usize..(t.offset + t.n_bytes) as usize]
    }

    /// Read a tensor's bytes from the file (not the map) into `dst`: keeps those pages out of our working set.
    pub fn read_into(&self, t: &TensorInfo, dst: &mut [u8]) -> Result<()> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = File::open(&self.files[t.file])?;
        f.seek(SeekFrom::Start(t.offset))?;
        f.read_exact(&mut dst[..t.n_bytes as usize])?;
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta.get(key)
    }

    pub fn arch(&self) -> &str {
        self.get("general.architecture").and_then(Value::as_str).unwrap_or("?")
    }

    /// `{arch}.{key}` as an integer
    pub fn hp(&self, key: &str) -> Option<u64> {
        self.get(&format!("{}.{key}", self.arch())).and_then(Value::as_u64)
    }

    pub fn hp_f32(&self, key: &str) -> Option<f32> {
        self.get(&format!("{}.{key}", self.arch())).and_then(Value::as_f32)
    }

    /// Total bytes over every file of the model.
    pub fn file_len(&self) -> u64 {
        self.maps.iter().map(|m| m.len() as u64).sum()
    }

    pub fn describe(&self) -> String {
        let mut s = format!(
            "GGUF v{} · {} file(s) · {} tensors · {:.2} GB\n",
            self.version,
            self.files.len(),
            self.tensors.len(),
            self.file_len() as f64 / 1e9
        );
        for (k, v) in &self.meta {
            s += &format!("{k} = {}\n", v.short());
        }
        let mut by_type: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        for t in &self.tensors {
            let e = by_type.entry(t.ty.name()).or_default();
            e.0 += 1;
            e.1 += t.n_bytes;
        }
        for (k, (n, b)) in by_type {
            s += &format!("{k}: {n} tensors, {:.2} GB\n", b as f64 / 1e9);
        }
        s
    }
}

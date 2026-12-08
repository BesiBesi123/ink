//! Compiles cuda/kernels.cu to a cubin (sm_89, RTX 4060) with nvcc; the engine loads it at runtime.
use std::{env, path::PathBuf, process::Command};

fn msvc_bin() -> Option<PathBuf> {
    let root = PathBuf::from(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC");
    let mut v: Vec<PathBuf> = std::fs::read_dir(&root).ok()?.flatten().map(|e| e.path()).collect();
    v.sort();
    v.pop().map(|p| p.join(r"bin\Hostx64\x64"))
}

fn main() {
    for (src, cubin) in [("cuda/kernels.cu", "kernels.cubin"), ("cuda/qwen4.cu", "qwen4.cubin")] {
        compile(src, cubin);
    }
}

fn compile(src: &str, cubin: &str) {
    println!("cargo:rerun-if-changed={src}");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join(cubin);
    let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5".into());
    let mut path = env::var("PATH").unwrap_or_default();
    if let Some(b) = msvc_bin() {
        path = format!("{};{path}", b.display());
    }
    let st = Command::new(PathBuf::from(&cuda).join(r"bin\nvcc.exe"))
        .env("PATH", path)
        .args(["-cubin", "-O3", "-arch=sm_89", "-lineinfo", src, "-o"])
        .arg(&out)
        .status()
        .expect("nvcc not found (set CUDA_PATH)");
    assert!(st.success(), "nvcc failed on {src}");
}

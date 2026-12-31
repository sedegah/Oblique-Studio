use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const MODELS: &[(&str, &str, u64)] = &[
    (
        "face_detection_yunet_2023mar.onnx",
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        200_000,
    ),
];

fn repo_root() -> PathBuf {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if cwd.join("weights").exists() {
        cwd
    } else if cwd.parent().map(|p| p.join("weights").exists()).unwrap_or(false) {
        cwd.parent().unwrap().to_path_buf()
    } else {
        cwd
    }
}

fn check_status(root: &Path) {
    println!("Oblique Studio — Pure Rust Environment Check");
    println!("Root: {}", root.display());
    for dll in ["onnxruntime.dll", "onnxruntime_providers_shared.dll", "DirectML.dll"] {
        let p = root.join("vendor").join("onnxruntime").join(dll);
        println!(
            "  DLL   {:<34} {}",
            dll,
            if p.is_file() { "OK" } else { "MISSING" }
        );
    }
    for model in [
        "realesr-general-x4v3.onnx",
        "realesr-general-x4v3.onnx.data",
        "codeformer.onnx",
        "u2netp.onnx",
        "face_detection_yunet_2023mar.onnx",
    ] {
        let p = root.join("weights").join(model);
        let size_mb = fs::metadata(&p).map(|m| m.len() as f64 / 1e6).unwrap_or(0.0);
        println!(
            "  MODEL {:<34} {}",
            model,
            if p.is_file() {
                format!("OK ({size_mb:.2} MB)")
            } else {
                "MISSING".into()
            }
        );
    }
}

fn setup_models(root: &Path) {
    let weights = root.join("weights");
    let _ = fs::create_dir_all(&weights);
    for &(name, url, min_bytes) in MODELS {
        let dest = weights.join(name);
        if fs::metadata(&dest).map(|m| m.len() >= min_bytes).unwrap_or(false) {
            println!("[OK] {name}");
            continue;
        }
        println!("Downloading {name}...");
        let status = Command::new("curl.exe")
            .args(["-L", "--fail", "-C", "-", "--retry", "5", "-o"])
            .arg(&dest)
            .arg(url)
            .status();
        match status {
            Ok(s) if s.success() => println!("[DONE] {name}"),
            _ => eprintln!("[ERR] Failed to download {name}"),
        }
    }
}

fn main() {
    let root = repo_root();
    match env::args().nth(1).as_deref() {
        Some("setup-models") => setup_models(&root),
        _ => check_status(&root),
    }
}

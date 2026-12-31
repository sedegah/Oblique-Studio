fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut res = winres::WindowsResource::new();
        let ico_path = std::path::Path::new("../web/brand/oblique.ico");
        if ico_path.exists() {
            res.set_icon(ico_path.to_str().unwrap());
        }
        res.set("ProductName", "Oblique Studio");
        res.set("FileDescription", "Oblique Studio");
        res.set("CompanyName", "Kimathi Sedegah");
        res.set("LegalCopyright", "Copyright (c) Oblique Studio");
        res.set("ProductVersion", "1.3.0.0");
        res.set("FileVersion", "1.3.0.0");
        if let Err(e) = res.compile() {
            eprintln!("cargo:warning=winres failed: {e}");
        }
    }
}

#![windows_subsystem = "windows"]

mod config;
mod imaging;
mod onnx;
mod params;
mod server;
mod store;

use crate::config::AppConfig;
use crate::onnx::OnnxEngine;
use crate::server::{build_router, AppState};
use crate::store::DocumentStore;
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoop};
use tao::window::WindowBuilder;
use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE};
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    FindWindowW, MessageBoxW, SetForegroundWindow, ShowWindow, MB_ICONERROR, MB_OK, SW_RESTORE,
};
use wry::{WebContext, WebViewBuilder};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn to_wide(s: &str) -> Vec<u16> {
    let mut v: Vec<u16> = s.encode_utf16().collect();
    v.push(0);
    v
}

struct SingleInstanceGuard(HANDLE);

impl SingleInstanceGuard {
    fn acquire() -> Option<Self> {
        let name = to_wide("Local\\ObliqueStudioSingleInstance");
        unsafe {
            let handle = CreateMutexW(std::ptr::null(), 0, name.as_ptr());
            if handle.is_null() {
                return None;
            }
            if GetLastError() == ERROR_ALREADY_EXISTS {
                CloseHandle(handle);
                return None;
            }
            Some(Self(handle))
        }
    }
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.0.is_null() {
                CloseHandle(self.0);
            }
        }
    }
}

fn focus_existing_window() {
    let title = to_wide("Oblique Studio");
    unsafe {
        let hwnd = FindWindowW(std::ptr::null(), title.as_ptr());
        if !hwnd.is_null() {
            ShowWindow(hwnd, SW_RESTORE);
            SetForegroundWindow(hwnd);
        }
    }
}

fn log_line(log_path: &Path, msg: &str) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = writeln!(f, "[{secs}] {msg}");
    }
}

fn percent_encode_uri_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 3);
    for b in input.bytes() {
        let unreserved = b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~');
        if unreserved {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn initial_open_file_arg() -> Option<PathBuf> {
    let arg = env::args_os().nth(1)?;
    let path = PathBuf::from(arg);
    if path.is_file() {
        Some(path)
    } else {
        None
    }
}

fn show_native_dialog(title: &str, message: &str) {
    let t = to_wide(title);
    let m = to_wide(message);
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            m.as_ptr(),
            t.as_ptr(),
            MB_OK | MB_ICONERROR,
        );
    }
}

fn open_in_browser(url: &str) {
    let _ = Command::new("cmd")
        .args(["/C", "start", "", url])
        .creation_flags(CREATE_NO_WINDOW)
        .spawn();
}

fn start_embedded_server(cfg: AppConfig) -> Result<u16, String> {
    let (tx, rx) = mpsc::channel::<Result<u16, String>>();
    thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
        {
            Ok(r) => r,
            Err(e) => {
                let _ = tx.send(Err(format!("Tokio runtime error: {e}")));
                return;
            }
        };
        rt.block_on(async move {
            let listener = match tokio::net::TcpListener::bind("127.0.0.1:0").await {
                Ok(l) => l,
                Err(e) => {
                    let _ = tx.send(Err(format!("Bind failed: {e}")));
                    return;
                }
            };
            let port = match listener.local_addr() {
                Ok(addr) => addr.port(),
                Err(e) => {
                    let _ = tx.send(Err(format!("Local addr failed: {e}")));
                    return;
                }
            };
            let state = Arc::new(AppState {
                onnx: OnnxEngine::new(cfg.clone()),
                docs: DocumentStore::new(),
                cfg,
            });
            let router = build_router(state);
            let _ = tx.send(Ok(port));
            let _ = axum::serve(listener, router).await;
        });
    });

    rx.recv()
        .map_err(|_| "Embedded server thread exited unexpectedly".to_string())?
}

fn main() {
    let _instance_guard = match SingleInstanceGuard::acquire() {
        Some(g) => g,
        None => {
            focus_existing_window();
            return;
        }
    };

    let open_file = initial_open_file_arg();
    let cfg = AppConfig::discover();
    let launcher_log = cfg.logs_dir.join("oblique-launcher.log");

    log_line(
        &launcher_log,
        &format!(
            "Oblique Studio (Pure Rust + DirectML) starting. app_root={} data_dir={} webview_dir={}",
            cfg.app_root.display(),
            cfg.data_dir.display(),
            cfg.webview_dir.display()
        ),
    );

    // Ensure WebView2 never writes into read-only WindowsApps
    env::set_var("WEBVIEW2_USER_DATA_FOLDER", &cfg.webview_dir);

    let port = match start_embedded_server(cfg.clone()) {
        Ok(p) => p,
        Err(e) => {
            log_line(&launcher_log, &format!("Server startup failed: {e}"));
            show_native_dialog("Oblique Studio", &e);
            return;
        }
    };

    let url = match open_file {
        Some(path) => format!(
            "http://127.0.0.1:{port}/?open={}",
            percent_encode_uri_component(&path.to_string_lossy())
        ),
        None => format!("http://127.0.0.1:{port}"),
    };
    log_line(&launcher_log, &format!("Embedded server listening at {url}"));

    let event_loop = EventLoop::new();
    let window = match WindowBuilder::new()
        .with_title("Oblique Studio")
        .with_inner_size(LogicalSize::new(1360.0, 860.0))
        .with_min_inner_size(LogicalSize::new(1024.0, 680.0))
        .build(&event_loop)
    {
        Ok(w) => w,
        Err(e) => {
            let msg = format!("Failed to create window: {e}");
            log_line(&launcher_log, &msg);
            show_native_dialog("Oblique Studio", &msg);
            return;
        }
    };

    let mut web_context = WebContext::new(Some(cfg.webview_dir.clone()));
    let _webview = match WebViewBuilder::with_web_context(&mut web_context)
        .with_background_color((11, 11, 15, 255))
        .with_url(&url)
        .build(&window)
    {
        Ok(wv) => {
            log_line(&launcher_log, "WebView2 initialized cleanly.");
            wv
        }
        Err(e) => {
            log_line(
                &launcher_log,
                &format!("WebView2 unavailable ({e}); opening in default browser."),
            );
            open_in_browser(&url);
            show_native_dialog(
                "Oblique Studio — Browser Mode",
                &format!(
                    "Microsoft Edge WebView2 Runtime could not be started ({e}), so Oblique Studio opened in your browser at {url}.\n\nKeep this dialog open while using Oblique Studio. Click OK when finished."
                ),
            );
            return;
        }
    };

    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;
        if let Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } = event
        {
            log_line(&launcher_log, "Window closed; exiting.");
            *control_flow = ControlFlow::Exit;
        }
    });
}

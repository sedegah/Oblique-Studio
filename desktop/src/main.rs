#![windows_subsystem = "windows"]

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::windows::io::AsRawHandle;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
use tao::platform::windows::{IconExtWindows, WindowExtWindows};
use tao::window::{Icon, WindowBuilder};
use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, ERROR_ALREADY_EXISTS, HANDLE, HWND};
use windows_sys::Win32::Graphics::Dwm::DwmSetWindowAttribute;
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::Threading::CreateMutexW;
use windows_sys::Win32::UI::WindowsAndMessaging::{
    FindWindowW, MessageBoxW, SetForegroundWindow, ShowWindow, MB_ICONERROR, MB_OK, SW_RESTORE,
};
use wry::{WebContext, WebViewBuilder};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

enum UserEvent {
    BackendReady(String),
    BackendFailed(String),
}

struct JobGuard(HANDLE);

impl JobGuard {
    fn create_kill_on_close() -> Option<Self> {
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const _,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                CloseHandle(job);
                return None;
            }
            Some(Self(job))
        }
    }

    fn assign(&self, child: &Child) {
        unsafe {
            let handle = child.as_raw_handle() as HANDLE;
            AssignProcessToJobObject(self.0, handle);
        }
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.0.is_null() {
                CloseHandle(self.0);
            }
        }
    }
}

fn local_app_data_dir() -> PathBuf {
    if let Ok(local) = env::var("LOCALAPPDATA") {
        if !local.trim().is_empty() {
            return PathBuf::from(local).join("Oblique");
        }
    }
    if let Ok(profile) = env::var("USERPROFILE") {
        if !profile.trim().is_empty() {
            return PathBuf::from(profile)
                .join("AppData")
                .join("Local")
                .join("Oblique");
        }
    }
    env::temp_dir().join("Oblique")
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

fn find_free_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn check_backend_ready(port: u16) -> bool {
    let addr = format!("127.0.0.1:{port}");
    if let Ok(mut stream) = TcpStream::connect_timeout(
        &addr.parse().unwrap(),
        Duration::from_millis(800),
    ) {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(1200)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(1200)));
        let req = format!(
            "GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
        );
        if stream.write_all(req.as_bytes()).is_ok() {
            let mut buf = [0u8; 64];
            if let Ok(n) = stream.read(&mut buf) {
                if n > 0 {
                    let head = String::from_utf8_lossy(&buf[..n]);
                    if head.contains("200 OK") {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn find_engine_binary(exe_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        exe_dir.join("ObliqueEngine.exe"),
        exe_dir.join("engine").join("ObliqueEngine.exe"),
        exe_dir.join("dist").join("Oblique").join("ObliqueEngine.exe"),
    ];
    candidates.into_iter().find(|p| p.exists())
}

fn spawn_engine(
    exe_dir: &Path,
    data_dir: &Path,
    engine_log: &Path,
    port: u16,
    log_path: &Path,
) -> Result<Child, String> {
    let engine_exe = find_engine_binary(exe_dir).ok_or_else(|| {
        format!(
            "ObliqueEngine.exe was not found next to Oblique.exe ({})",
            exe_dir.display()
        )
    })?;

    log_line(
        log_path,
        &format!(
            "Spawning engine: {} --host 127.0.0.1 --port {port}",
            engine_exe.display()
        ),
    );

    let stdout_file = File::create(engine_log)
        .map_err(|e| format!("Failed to create engine log {}: {e}", engine_log.display()))?;
    let stderr_file = stdout_file
        .try_clone()
        .map_err(|e| format!("Failed to clone engine log handle: {e}"))?;

    let app_root = engine_exe
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| exe_dir.to_path_buf());

    let mut cmd = Command::new(&engine_exe);
    cmd.arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string())
        .current_dir(data_dir)
        .env("OBLIQUE_STORE_MODE", "1")
        .env("OBLIQUE_APP_ROOT", &app_root)
        .env("PYTHONUTF8", "1")
        .env("PYTHONUNBUFFERED", "1")
        .stdout(Stdio::from(stdout_file))
        .stderr(Stdio::from(stderr_file))
        .creation_flags(CREATE_NO_WINDOW);

    cmd.spawn()
        .map_err(|e| format!("Failed to launch {}: {e}", engine_exe.display()))
}

fn read_log_tail(path: &Path, max_chars: usize) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    if text.len() <= max_chars {
        text
    } else {
        text[text.len().saturating_sub(max_chars)..].to_string()
    }
}

fn escape_html(input: &str) -> String {
    input
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn loading_html() -> &'static str {
    r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  html, body {
    margin: 0;
    width: 100%;
    height: 100%;
    background: #0b0b0f;
    color: #f2f0ea;
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    user-select: none;
  }
  .wrap {
    text-align: center;
    width: 320px;
  }
  .mark {
    width: 48px;
    height: 48px;
    margin: 0 auto 20px;
    border-radius: 12px;
    background: linear-gradient(135deg, #f2f0ea 0%, #8f8b82 100%);
    transform: skewX(-12deg);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55);
  }
  h1 {
    margin: 0 0 8px;
    font-size: 20px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }
  p {
    margin: 0 0 22px;
    font-size: 13px;
    color: #9a9aa6;
  }
  .bar {
    width: 100%;
    height: 3px;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 99px;
    overflow: hidden;
  }
  .bar > span {
    display: block;
    width: 42%;
    height: 100%;
    background: #f2f0ea;
    border-radius: 99px;
    animation: slide 1.15s ease-in-out infinite;
  }
  @keyframes slide {
    0% { transform: translateX(-110%); }
    100% { transform: translateX(260%); }
  }
</style>
</head>
<body>
  <div class="wrap">
    <div class="mark"></div>
    <h1>Oblique Studio</h1>
    <p>Starting local imaging engine…</p>
    <div class="bar"><span></span></div>
  </div>
</body>
</html>"#
}

fn error_html(reason: &str, log_path: &Path, engine_log: &Path) -> String {
    let tail = read_log_tail(engine_log, 2200);
    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<style>
  html, body {{
    margin: 0;
    width: 100%;
    height: 100%;
    background: #0b0b0f;
    color: #f2f0ea;
    font-family: "Segoe UI", Arial, sans-serif;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  main {{
    max-width: 720px;
    width: calc(100% - 64px);
    padding: 32px;
    background: #14141b;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
  }}
  h1 {{ margin: 0 0 10px; font-size: 20px; font-weight: 600; }}
  p {{ margin: 0 0 12px; color: #b5b5c0; line-height: 1.55; font-size: 13.5px; }}
  pre {{
    margin: 14px 0 0;
    padding: 14px;
    background: #0b0b0f;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 8px;
    color: #d8d8e0;
    font-size: 12px;
    max-height: 260px;
    overflow: auto;
    white-space: pre-wrap;
    word-break: break-word;
  }}
  code {{ color: #f2f0ea; }}
</style>
</head>
<body>
  <main>
    <h1>Oblique Studio could not start its local engine</h1>
    <p>{}</p>
    <p>Launcher log: <code>{}</code><br>Engine log: <code>{}</code></p>
    <pre>{}</pre>
  </main>
</body>
</html>"#,
        escape_html(reason),
        escape_html(&log_path.display().to_string()),
        escape_html(&engine_log.display().to_string()),
        escape_html(if tail.trim().is_empty() {
            "(no engine output recorded)"
        } else {
            &tail
        })
    )
}

fn show_native_error(title: &str, message: &str) {
    let mut t: Vec<u16> = title.encode_utf16().collect();
    t.push(0);
    let mut m: Vec<u16> = message.encode_utf16().collect();
    m.push(0);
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

fn wait_for_backend(
    port: u16,
    child: Arc<Mutex<Option<Child>>>,
    timeout: Duration,
) -> Result<(), String> {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if check_backend_ready(port) {
            return Ok(());
        }
        if let Ok(mut guard) = child.lock() {
            if let Some(ref mut proc) = *guard {
                if let Ok(Some(status)) = proc.try_wait() {
                    return Err(format!(
                        "ObliqueEngine exited unexpectedly before becoming ready (status: {status})."
                    ));
                }
            }
        }
        thread::sleep(Duration::from_millis(150));
    }
    Err(format!(
        "Timed out after {} seconds waiting for the local engine on http://127.0.0.1:{port}.",
        timeout.as_secs()
    ))
}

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

fn spawn_readiness_thread(
    port: u16,
    open_file: Option<PathBuf>,
    child: Arc<Mutex<Option<Child>>>,
    proxy: EventLoopProxy<UserEvent>,
    log_path: PathBuf,
) {
    thread::spawn(move || {
        match wait_for_backend(port, child, Duration::from_secs(60)) {
            Ok(()) => {
                let url = match open_file {
                    Some(path) => format!(
                        "http://127.0.0.1:{port}/?open={}",
                        percent_encode_uri_component(&path.to_string_lossy())
                    ),
                    None => format!("http://127.0.0.1:{port}"),
                };
                log_line(&log_path, &format!("Backend ready at {url}"));
                let _ = proxy.send_event(UserEvent::BackendReady(url));
            }
            Err(err) => {
                log_line(&log_path, &format!("Backend failed: {err}"));
                let _ = proxy.send_event(UserEvent::BackendFailed(err));
            }
        }
    });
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
    let app_data = local_app_data_dir();
    let data_dir = app_data.join("data");
    let logs_dir = data_dir.join("logs");
    let webview_dir = app_data.join("webview2");

    let _ = fs::create_dir_all(&logs_dir);
    let _ = fs::create_dir_all(&webview_dir);

    let launcher_log = logs_dir.join("oblique-launcher.log");
    let engine_log = logs_dir.join("oblique-engine.log");

    let exe_path = env::current_exe().unwrap_or_else(|_| PathBuf::from("Oblique.exe"));
    let exe_dir = exe_path
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));

    log_line(
        &launcher_log,
        &format!(
            "Oblique Rust shell starting. exe_dir={} data_dir={} webview_dir={}",
            exe_dir.display(),
            data_dir.display(),
            webview_dir.display()
        ),
    );

    // Ensure WebView2 never tries to write into read-only WindowsApps.
    env::set_var("WEBVIEW2_USER_DATA_FOLDER", &webview_dir);

    let port = match find_free_port() {
        Ok(p) => p,
        Err(e) => {
            let msg = format!("Could not allocate a local loopback port: {e}");
            log_line(&launcher_log, &msg);
            show_native_error("Oblique Studio", &msg);
            return;
        }
    };

    let job = JobGuard::create_kill_on_close();
    let child_arc: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
    let mut initial_spawn_error: Option<String> = None;

    match spawn_engine(&exe_dir, &data_dir, &engine_log, port, &launcher_log) {
        Ok(child) => {
            if let Some(ref j) = job {
                j.assign(&child);
            }
            if let Ok(mut guard) = child_arc.lock() {
                *guard = Some(child);
            }
        }
        Err(err) => {
            log_line(&launcher_log, &format!("Engine spawn failed: {err}"));
            initial_spawn_error = Some(err);
        }
    }

    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    let app_icon = Icon::from_path(exe_dir.join("web").join("brand").join("oblique.ico"), None)
        .ok()
        .or_else(|| Icon::from_resource(1, None).ok());

    let mut win_builder = WindowBuilder::new()
        .with_title("Oblique Studio")
        .with_inner_size(LogicalSize::new(1360.0, 860.0))
        .with_min_inner_size(LogicalSize::new(1024.0, 680.0));
    if let Some(icon) = app_icon {
        win_builder = win_builder.with_window_icon(Some(icon));
    }

    let window = match win_builder.build(&event_loop) {
        Ok(w) => {
            unsafe {
                let hwnd = w.hwnd() as HWND;
                let dark: i32 = 1;
                let _ = DwmSetWindowAttribute(
                    hwnd,
                    20, // DWMWA_USE_IMMERSIVE_DARK_MODE
                    &dark as *const _ as *const _,
                    std::mem::size_of::<i32>() as u32,
                );
                let caption_color: u32 = 0x000F_0B0B; // #0b0b0f in COLORREF (0x00BBGGRR)
                let _ = DwmSetWindowAttribute(
                    hwnd,
                    35, // DWMWA_CAPTION_COLOR (Windows 11)
                    &caption_color as *const _ as *const _,
                    std::mem::size_of::<u32>() as u32,
                );
            }
            w
        }
        Err(e) => {
            let msg = format!("Failed to create application window: {e}");
            log_line(&launcher_log, &msg);
            show_native_error("Oblique Studio", &msg);
            return;
        }
    };

    let mut web_context = WebContext::new(Some(webview_dir.clone()));
    let initial_html = match &initial_spawn_error {
        Some(err) => error_html(err, &launcher_log, &engine_log),
        None => loading_html().to_string(),
    };

    let webview_res = WebViewBuilder::with_web_context(&mut web_context)
        .with_background_color((11, 11, 15, 255))
        .with_html(&initial_html)
        .build(&window);

    let webview = match webview_res {
        Ok(wv) => {
            log_line(&launcher_log, "WebView2 initialized cleanly.");
            wv
        }
        Err(e) => {
            log_line(
                &launcher_log,
                &format!("WebView2 failed ({e}); falling back to default browser."),
            );
            if let Some(err) = initial_spawn_error {
                show_native_error("Oblique Studio", &err);
                return;
            }
            match wait_for_backend(port, Arc::clone(&child_arc), Duration::from_secs(60)) {
                Ok(()) => {
                    let url = format!("http://127.0.0.1:{port}");
                    open_in_browser(&url);
                    show_native_error(
                        "Oblique Studio — Browser Mode",
                        &format!(
                            "Microsoft Edge WebView2 Runtime could not be started ({e}), so Oblique Studio opened in your default web browser at {url}.\n\nKeep this message open while using Oblique Studio. Click OK when you are finished to close the local engine."
                        ),
                    );
                }
                Err(err) => {
                    show_native_error("Oblique Studio", &err);
                }
            }
            if let Ok(mut guard) = child_arc.lock() {
                if let Some(ref mut proc) = *guard {
                    let _ = proc.kill();
                }
            }
            drop(job);
            return;
        }
    };

    if initial_spawn_error.is_none() {
        spawn_readiness_thread(
            port,
            open_file,
            Arc::clone(&child_arc),
            proxy,
            launcher_log.clone(),
        );
    }

    let child_for_exit = Arc::clone(&child_arc);
    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;

        match event {
            Event::UserEvent(UserEvent::BackendReady(url)) => {
                if let Err(e) = webview.load_url(&url) {
                    log_line(&launcher_log, &format!("load_url failed: {e}"));
                    let html = error_html(
                        &format!("Failed to load {url}: {e}"),
                        &launcher_log,
                        &engine_log,
                    );
                    let _ = webview.load_html(&html);
                }
            }
            Event::UserEvent(UserEvent::BackendFailed(reason)) => {
                let html = error_html(&reason, &launcher_log, &engine_log);
                let _ = webview.load_html(&html);
            }
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                log_line(&launcher_log, "Window closed; shutting down engine.");
                if let Ok(mut guard) = child_for_exit.lock() {
                    if let Some(ref mut proc) = *guard {
                        let _ = proc.kill();
                    }
                }
                let _ = &job;
                *control_flow = ControlFlow::Exit;
            }
            _ => {}
        }
    });
}

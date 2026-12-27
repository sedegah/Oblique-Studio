from __future__ import annotations

import socket
import sys
import threading
import time
import traceback
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path

import uvicorn

_PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
_SRC_DIR = Path(__file__).resolve().parent
for _path in (_PROJECT_ROOT, _SRC_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

try:
    from .server import app
except ImportError:
    from server import app

def _data_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "data"
    return Path(__file__).resolve().parent.parent / "data"

def _log_path() -> Path:
    log_dir = _data_dir() / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / "oblique-desktop.log"

def _install_logging() -> None:
    try:
        path = _log_path()
        if sys.stdout is None:
            sys.stdout = open(path, "a", encoding="utf-8", buffering=1)
        if sys.stderr is None:
            sys.stderr = open(path, "a", encoding="utf-8", buffering=1)
        print(f"\n[{datetime.now().isoformat(timespec='seconds')}] Oblique launcher starting (frozen={getattr(sys, 'frozen', False)})")
    except Exception:
        pass

def _record_failure(context: str) -> None:
    try:
        with _log_path().open("a", encoding="utf-8") as fh:
            fh.write(f"\n[{datetime.now().isoformat(timespec='seconds')}] {context}\n")
            fh.write(traceback.format_exc())
    except Exception:
        pass

def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])

def _run_server(host: str, port: int) -> None:
    try:
        uvicorn.run(
            app,
            host=host,
            port=port,
            log_level="warning",
            log_config=None,
            access_log=False,
        )
    except BaseException:
        _record_failure(f"Backend server failed on {host}:{port}")
        raise

def _wait_for_backend(url: str, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/status", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False

def main() -> None:
    _install_logging()
    host = "127.0.0.1"
    port = _find_free_port(host)
    url = f"http://{host}:{port}"

    server_thread = threading.Thread(target=_run_server, args=(host, port), daemon=True)
    server_thread.start()

    backend_ready = _wait_for_backend(url)
    if not backend_ready:
        _record_failure(f"Backend did not become ready at {url} within 30 seconds")
        error_html = f"""
        <html><body style="margin:0;background:#111216;color:#f2f0ea;font-family:Segoe UI,Arial,sans-serif;
        display:grid;place-items:center;height:100vh"><main style="max-width:620px;padding:32px">
        <h1 style="font-weight:600">Oblique couldn't start its local engine.</h1>
        <p style="color:#a8a8b0;line-height:1.6">Details were written to the launcher log. Close this window,
        check the log, and launch <code>dist\\Oblique\\Oblique.exe</code> again.</p>
        <p style="color:#a8a8b0;word-break:break-all">{_log_path()}</p>
        </main></body></html>
        """
        window_args = {"html": error_html}
        window_kwargs = {"width": 820, "height": 520}
    else:
        window_args = {"url": url}
        window_kwargs = {"width": 1360, "height": 860, "min_size": (1024, 680)}

    try:
        import webview

        webview.create_window("Oblique", **window_args, **window_kwargs)
        webview.start()
    except ImportError:
        print(f"pywebview not installed - opening Oblique in browser at {url}")
        print("Tip: pip install pywebview for a standalone native Windows window.")
        webbrowser.open(url)
        server_thread.join()

if __name__ == "__main__":
    main()

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::env;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use muda::{Menu, PredefinedMenuItem, Submenu};
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder};
use tao::window::WindowBuilder;
use wry::WebViewBuilder;

#[derive(Debug, Clone)]
enum AppEvent {
    BackendReady(String),
    BackendFailed(String),
}

const SPLASH_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  html, body {
    margin: 0; width: 100%; height: 100%;
    background: #09090a; color: #f4f4f5;
    font-family: "Inter", "Segoe UI", system-ui, sans-serif;
    display: flex; align-items: center; justify-content: center;
    user-select: none;
  }
  .box { text-align: center; max-width: 360px; padding: 24px; }
  .title { font-size: 13px; font-weight: 600; letter-spacing: 0.04em; text-transform: uppercase; color: #f4f4f5; }
  .sub { font-size: 11.5px; color: #686870; margin-top: 6px; font-family: Consolas, monospace; }
  .bar {
    margin-top: 16px; width: 160px; height: 2px;
    background: #1e1e22; overflow: hidden; margin-left: auto; margin-right: auto;
  }
  .fill {
    width: 40%; height: 100%; background: #f4f4f5;
    animation: slide 1.0s infinite ease-in-out;
  }
  @keyframes slide {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(260%); }
  }
</style>
</head>
<body>
  <div class="box">
    <div class="title">RestoreVideo</div>
    <div class="sub" id="msg">Initializing local video engine …</div>
    <div class="bar"><div class="fill"></div></div>
  </div>
  <script>
    (function(){
      var lang = (navigator.language || "en").toLowerCase();
      var el = document.getElementById("msg");
      if (lang.startsWith("de")) el.textContent = "Initialisiere lokale Video-Engine …";
      else if (lang.startsWith("fr")) el.textContent = "Initialisation du moteur vidéo local …";
      else if (lang.startsWith("es")) el.textContent = "Inicializando motor de vídeo local …";
      else if (lang.startsWith("ja")) el.textContent = "ローカル動画エンジンを初期化中 …";
      else if (lang.startsWith("zh")) el.textContent = "正在初始化本地视频引擎 …";
    })();
  </script>
</body>
</html>"#;

fn pick_free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or(8430)
}

fn resolve_project_root() -> PathBuf {
    if let Ok(explicit) = env::var("RESTOREVIDEO_ROOT") {
        let p = PathBuf::from(explicit);
        if p.is_dir() {
            return p;
        }
    }

    if let Ok(exe) = env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            for rel in ["project_root.txt", "../Resources/project_root.txt"] {
                let marker = exe_dir.join(rel);
                if let Ok(txt) = std::fs::read_to_string(&marker) {
                    let candidate = PathBuf::from(txt.trim());
                    if candidate.is_dir() {
                        return candidate;
                    }
                }
            }
            let bundled_engine = exe_dir.join("../Resources/engine");
            if bundled_engine.join("pyproject.toml").is_file() {
                return std::fs::canonicalize(&bundled_engine).unwrap_or(bundled_engine);
            }
        }

        let mut cur: Option<&Path> = exe.parent();
        while let Some(dir) = cur {
            if dir.join("pyproject.toml").is_file() && dir.join("src/restorevideo").is_dir() {
                return dir.to_path_buf();
            }
            cur = dir.parent();
        }
    }

    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn resolve_python_executable(root: &Path) -> PathBuf {
    if let Ok(py) = env::var("RESTOREVIDEO_PYTHON") {
        let p = PathBuf::from(py);
        if p.is_file() {
            return p;
        }
    }

    #[cfg(target_os = "windows")]
    {
        let win_venv_w = root.join(".venv\\Scripts\\pythonw.exe");
        if win_venv_w.is_file() {
            return win_venv_w;
        }
        let win_venv = root.join(".venv\\Scripts\\python.exe");
        if win_venv.is_file() {
            return win_venv;
        }
        PathBuf::from("python")
    }

    #[cfg(not(target_os = "windows"))]
    {
        let unix_venv = root.join(".venv/bin/python");
        if unix_venv.is_file() {
            return unix_venv;
        }
        if let Ok(home) = env::var("HOME") {
            let app_support_venv = PathBuf::from(home)
                .join("Library/Application Support/RestoreVideo/.venv/bin/python");
            if app_support_venv.is_file() {
                return app_support_venv;
            }
        }
        PathBuf::from("python3")
    }
}

fn augmented_path_env() -> String {
    let existing = env::var("PATH").unwrap_or_default();
    #[cfg(target_os = "macos")]
    {
        let home = env::var("HOME").unwrap_or_default();
        let extra = format!(
            "/opt/homebrew/bin:/usr/local/bin:{}/.local/bin:{}/.cargo/bin",
            home, home
        );
        if existing.is_empty() {
            extra
        } else {
            format!("{}:{}", extra, existing)
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        existing
    }
}

#[cfg(target_os = "macos")]
fn ensure_macos_app_venv(root: &Path) -> Result<(), String> {
    if root.join(".venv/bin/python").is_file() {
        return Ok(());
    }
    let home = env::var("HOME").map_err(|_| "HOME not set.".to_string())?;
    let app_support = PathBuf::from(&home).join("Library/Application Support/RestoreVideo");
    let venv_dir = app_support.join(".venv");
    let venv_py = venv_dir.join("bin/python");
    let stamp_file = venv_dir.join(".engine_version");
    let current_ver = env!("CARGO_PKG_VERSION");

    if venv_py.is_file() {
        if let Ok(stamped) = std::fs::read_to_string(&stamp_file) {
            if stamped.trim() == current_ver {
                return Ok(());
            }
        }
    }

    let _ = std::fs::create_dir_all(&app_support);
    let path_env = augmented_path_env();

    let uv_ok = Command::new("sh")
        .args(["-c", "command -v uv >/dev/null 2>&1"])
        .env("PATH", &path_env)
        .status()
        .map(|s| s.success())
        .unwrap_or(false);

    if !uv_ok {
        let st = Command::new("sh")
            .args(["-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
            .env("PATH", &path_env)
            .status()
            .map_err(|e| format!("uv bootstrap failed: {}", e))?;
        if !st.success() {
            return Err("Could not install uv automatically.".to_string());
        }
    }

    if !venv_py.is_file() {
        let st_venv = Command::new("uv")
            .args(["venv", "--python", "3.12"])
            .arg(&venv_dir)
            .env("PATH", &path_env)
            .status()
            .map_err(|e| format!("Failed creating Python 3.12 venv: {}", e))?;
        if !st_venv.success() {
            return Err("uv venv --python 3.12 failed.".to_string());
        }
    }

    let st_pip = Command::new("uv")
        .args(["pip", "install", "--python"])
        .arg(&venv_py)
        .arg(root)
        .env("PATH", &path_env)
        .status()
        .map_err(|e| format!("Failed installing RestoreVideo engine deps: {}", e))?;
    if !st_pip.success() {
        return Err("uv pip install of RestoreVideo engine failed.".to_string());
    }

    let _ = std::fs::write(&stamp_file, current_ver);
    Ok(())
}

fn open_engine_log() -> Option<(Stdio, Stdio)> {
    #[cfg(target_os = "windows")]
    let base = env::var("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir())
        .join("RestoreVideo");
    #[cfg(target_os = "macos")]
    let base = env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir())
        .join("Library/Application Support/RestoreVideo");
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let base = env::var("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| env::temp_dir())
        .join("RestoreVideo");

    let _ = std::fs::create_dir_all(&base);
    let log_path = base.join("engine.log");
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&log_path)
        .ok()?;
    let err_file = file.try_clone().ok()?;
    Some((Stdio::from(file), Stdio::from(err_file)))
}

fn spawn_python_backend(root: &Path, port: u16) -> Result<Child, String> {
    let python = resolve_python_executable(root);
    let (out_stdio, err_stdio) = open_engine_log().unwrap_or((Stdio::null(), Stdio::null()));
    let mut cmd = Command::new(&python);
    cmd.current_dir(root)
        .args([
            "-m",
            "restorevideo.server",
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
        ])
        .env("PATH", augmented_path_env())
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8:replace")
        .stdin(Stdio::null())
        .stdout(out_stdio)
        .stderr(err_stdio);

    let src_dir = root.join("src");
    if src_dir.is_dir() && env::var_os("PYTHONPATH").is_none() {
        cmd.env("PYTHONPATH", &src_dir);
    }

    let bundled_bin = root.join("bin");
    if bundled_bin.is_dir() && env::var_os("RESTOREVIDEO_BIN_DIR").is_none() {
        cmd.env("RESTOREVIDEO_BIN_DIR", &bundled_bin);
    }

    let ui_dist = root.join("desktop-ui/dist");
    if ui_dist.is_dir() {
        cmd.env("RESTOREVIDEO_UI_DIST", &ui_dist);
    }

    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    cmd.spawn()
        .map_err(|e| format!("Could not start Python backend ({:?}): {}", python, e))
}

fn check_health(port: u16) -> bool {
    let addr: SocketAddr = format!("127.0.0.1:{}", port).parse().unwrap();
    if let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(250)) {
        let _ = stream.set_read_timeout(Some(Duration::from_millis(350)));
        let req = format!(
            "GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
            port
        );
        if stream.write_all(req.as_bytes()).is_ok() {
            let mut resp = String::new();
            let _ = stream.read_to_string(&mut resp);
            return resp.contains("200 OK") && resp.contains("\"ok\":true");
        }
    }
    false
}

fn build_native_menu() -> Menu {
    let menu = Menu::new();
    let app_submenu = Submenu::new("RestoreVideo", true);
    let _ = app_submenu.append(&PredefinedMenuItem::about(None, None));
    let _ = app_submenu.append(&PredefinedMenuItem::separator());
    let _ = app_submenu.append(&PredefinedMenuItem::hide(None));
    let _ = app_submenu.append(&PredefinedMenuItem::hide_others(None));
    let _ = app_submenu.append(&PredefinedMenuItem::show_all(None));
    let _ = app_submenu.append(&PredefinedMenuItem::separator());
    let _ = app_submenu.append(&PredefinedMenuItem::quit(None));

    let edit_submenu = Submenu::new("Edit", true);
    let _ = edit_submenu.append(&PredefinedMenuItem::undo(None));
    let _ = edit_submenu.append(&PredefinedMenuItem::redo(None));
    let _ = edit_submenu.append(&PredefinedMenuItem::separator());
    let _ = edit_submenu.append(&PredefinedMenuItem::cut(None));
    let _ = edit_submenu.append(&PredefinedMenuItem::copy(None));
    let _ = edit_submenu.append(&PredefinedMenuItem::paste(None));
    let _ = edit_submenu.append(&PredefinedMenuItem::select_all(None));

    let window_submenu = Submenu::new("Window", true);
    let _ = window_submenu.append(&PredefinedMenuItem::minimize(None));
    let _ = window_submenu.append(&PredefinedMenuItem::maximize(None));
    let _ = window_submenu.append(&PredefinedMenuItem::close_window(None));

    let _ = menu.append(&app_submenu);
    let _ = menu.append(&edit_submenu);
    let _ = menu.append(&window_submenu);
    menu
}

fn stop_backend(child_slot: &Arc<Mutex<Option<Child>>>) {
    if let Ok(mut guard) = child_slot.lock() {
        if let Some(mut child) = guard.take() {
            #[cfg(target_os = "windows")]
            {
                use std::os::windows::process::CommandExt;
                const CREATE_NO_WINDOW: u32 = 0x08000000;
                let pid = child.id().to_string();
                let _ = Command::new("taskkill")
                    .args(["/F", "/T", "/PID", &pid])
                    .creation_flags(CREATE_NO_WINDOW)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
            }
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn main() {
    let root = resolve_project_root();
    let port = pick_free_port();
    let url = format!("http://127.0.0.1:{}/", port);

    let event_loop = EventLoopBuilder::<AppEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    let menu = build_native_menu();
    #[cfg(target_os = "macos")]
    menu.init_for_nsapp();

    let window = WindowBuilder::new()
        .with_title("RestoreVideo Studio")
        .with_inner_size(LogicalSize::new(1380.0, 880.0))
        .with_min_inner_size(LogicalSize::new(1024.0, 660.0))
        .build(&event_loop)
        .expect("Failed to create desktop window");

    #[cfg(target_os = "windows")]
    {
        use tao::platform::windows::WindowExtWindows;
        unsafe {
            let _ = menu.init_for_hwnd(window.hwnd() as isize);
        }
    }

    let webview = WebViewBuilder::new()
        .with_html(SPLASH_HTML)
        .with_devtools(true)
        .build(&window)
        .expect("Failed to create native WebView");

    let backend_child: Arc<Mutex<Option<Child>>> = Arc::new(Mutex::new(None));
    let child_slot_bg = Arc::clone(&backend_child);
    let root_bg = root.clone();
    let target_url = url.clone();
    thread::spawn(move || {
        #[cfg(target_os = "macos")]
        if let Err(e) = ensure_macos_app_venv(&root_bg) {
            let _ = proxy.send_event(AppEvent::BackendFailed(e));
            return;
        }

        match spawn_python_backend(&root_bg, port) {
            Ok(child) => {
                *child_slot_bg.lock().unwrap() = Some(child);
                let deadline = Instant::now() + Duration::from_secs(30);
                while Instant::now() < deadline {
                    if check_health(port) {
                        let _ = proxy.send_event(AppEvent::BackendReady(target_url));
                        return;
                    }
                    thread::sleep(Duration::from_millis(150));
                }
                let _ = proxy.send_event(AppEvent::BackendFailed(
                    "Timeout starting local Python video engine.".to_string(),
                ));
            }
            Err(err_msg) => {
                let _ = proxy.send_event(AppEvent::BackendFailed(err_msg));
            }
        }
    });

    let cleanup_ref = Arc::clone(&backend_child);
    event_loop.run(move |event, _, control_flow| {
        *control_flow = ControlFlow::Wait;

        match event {
            Event::UserEvent(AppEvent::BackendReady(ready_url)) => {
                let _ = webview.load_url(&ready_url);
            }
            Event::UserEvent(AppEvent::BackendFailed(err)) => {
                let escaped = err.replace('\'', "\\'").replace('\n', " ");
                let _ = webview.evaluate_script(&format!(
                    "document.getElementById('msg').innerText = 'Startup error: {}';",
                    escaped
                ));
            }
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                stop_backend(&cleanup_ref);
                *control_flow = ControlFlow::Exit;
            }
            Event::LoopDestroyed => {
                stop_backend(&cleanup_ref);
            }
            _ => {}
        }
    });
}

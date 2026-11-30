use anyhow::{Context, Result};
use brainrust_core::BrainRustConfig;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Copy)]
pub enum ServiceAction {
    Install { lan: bool, port: Option<u16> },
    Uninstall,
    Start,
    Stop,
    Status,
}

pub fn handle_service_command(data_dir: &Path, action: ServiceAction) -> Result<()> {
    match action {
        ServiceAction::Install { lan, port } => install_service(data_dir, lan, port),
        ServiceAction::Uninstall => uninstall_service(data_dir),
        ServiceAction::Start => start_service(data_dir),
        ServiceAction::Stop => stop_service(data_dir),
        ServiceAction::Status => status_service(data_dir),
    }
}

fn resolve_exe_and_bind(
    data_dir: &Path,
    lan: bool,
    port_override: Option<u16>,
) -> Result<(PathBuf, String, u16)> {
    let exe = std::env::current_exe().context("Could not resolve current brainrust binary path")?;
    let mut cfg = BrainRustConfig::load_or_default(data_dir)?;
    let mut dirty = false;
    if lan && cfg.http_host != "0.0.0.0" {
        cfg.http_host = "0.0.0.0".to_string();
        dirty = true;
    }
    if let Some(p) = port_override {
        if cfg.http_port != p {
            cfg.http_port = p;
            dirty = true;
        }
    }
    if dirty {
        cfg.save(data_dir)?;
    }
    Ok((exe, cfg.http_host, cfg.http_port))
}

fn install_service(data_dir: &Path, lan: bool, port_override: Option<u16>) -> Result<()> {
    let (exe, host, port) = resolve_exe_and_bind(data_dir, lan, port_override)?;

    #[cfg(target_os = "windows")]
    {
        let startup_dir = dirs::data_dir()
            .context("Could not locate Roaming AppData directory")?
            .join("Microsoft")
            .join("Windows")
            .join("Start Menu")
            .join("Programs")
            .join("Startup");
        std::fs::create_dir_all(&startup_dir)?;
        let vbs_path = startup_dir.join("BrainRustServer.vbs");
        let cmd_str = format!(
            "\"\"\"{}\"\"\" --data-dir \"\"\"{}\"\"\" serve --http --host {} --port {}",
            exe.display(),
            data_dir.display(),
            host,
            port
        );
        let vbs_content = format!(
            "Set WshShell = CreateObject(\"WScript.Shell\")\r\n\
             WshShell.Run {cmd_str}, 0, False\r\n"
        );
        // Wait: quote inner args cleanly using VBScript Chr(34) so spaces in paths never break
        let safe_vbs = format!(
            "Set WshShell = CreateObject(\"WScript.Shell\")\r\n\
             q = Chr(34)\r\n\
             cmd = q & \"{}\" & q & \" --data-dir \" & q & \"{}\" & q & \" serve --http --host {} --port {}\"\r\n\
             WshShell.Run cmd, 0, False\r\n",
            exe.display().to_string().replace('"', ""),
            data_dir.display().to_string().replace('"', ""),
            host,
            port
        );
        let _ = vbs_content;
        std::fs::write(&vbs_path, safe_vbs)?;
        println!("Installed Windows hidden startup launcher: {}", vbs_path.display());

        // Start immediately in background
        start_service(data_dir)?;
        return Ok(());
    }

    #[cfg(target_os = "linux")]
    {
        let home = dirs::home_dir().context("Could not locate home directory")?;
        let unit_dir = home.join(".config/systemd/user");
        std::fs::create_dir_all(&unit_dir)?;
        let unit_path = unit_dir.join("brainrust.service");
        let unit = format!(
            "[Unit]\n\
             Description=BrainRust Local Encrypted MCP Memory Server\n\
             After=network.target\n\n\
             [Service]\n\
             Type=simple\n\
             ExecStart=\"{}\" --data-dir \"{}\" serve --http --host {} --port {}\n\
             Restart=on-failure\n\
             RestartSec=3\n\n\
             [Install]\n\
             WantedBy=default.target\n",
            exe.display(),
            data_dir.display(),
            host,
            port
        );
        std::fs::write(&unit_path, unit)?;
        let _ = Command::new("systemctl").args(["--user", "daemon-reload"]).status();
        let st = Command::new("systemctl")
            .args(["--user", "enable", "--now", "brainrust.service"])
            .status()
            .context("Failed to execute systemctl --user enable --now brainrust.service")?;
        if !st.success() {
            anyhow::bail!("systemctl --user enable --now brainrust.service exited with {st}");
        }
        println!("Installed & started user systemd service: {}", unit_path.display());
        return Ok(());
    }

    #[cfg(target_os = "macos")]
    {
        let home = dirs::home_dir().context("Could not locate home directory")?;
        let agents_dir = home.join("Library/LaunchAgents");
        std::fs::create_dir_all(&agents_dir)?;
        let plist_path = agents_dir.join("io.brainrust.server.plist");
        let log_dir = data_dir.join("logs");
        std::fs::create_dir_all(&log_dir)?;
        let plist = format!(
            "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\
             <!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n\
             <plist version=\"1.0\">\n\
             <dict>\n\
               <key>Label</key><string>io.brainrust.server</string>\n\
               <key>ProgramArguments</key>\n\
               <array>\n\
                 <string>{}</string>\n\
                 <string>--data-dir</string>\n\
                 <string>{}</string>\n\
                 <string>serve</string>\n\
                 <string>--http</string>\n\
                 <string>--host</string>\n\
                 <string>{}</string>\n\
                 <string>--port</string>\n\
                 <string>{}</string>\n\
               </array>\n\
               <key>RunAtLoad</key><true/>\n\
               <key>KeepAlive</key><true/>\n\
               <key>StandardOutPath</key><string>{}/brainrust.out.log</string>\n\
               <key>StandardErrorPath</key><string>{}/brainrust.err.log</string>\n\
             </dict>\n\
             </plist>\n",
            exe.display(),
            data_dir.display(),
            host,
            port,
            log_dir.display(),
            log_dir.display()
        );
        std::fs::write(&plist_path, plist)?;
        let _ = Command::new("launchctl").args(["unload", plist_path.to_str().unwrap()]).status();
        let st = Command::new("launchctl")
            .args(["load", "-w", plist_path.to_str().unwrap()])
            .status()
            .context("Failed to execute launchctl load")?;
        if !st.success() {
            anyhow::bail!("launchctl load failed with {st}");
        }
        println!("Installed & started macOS LaunchAgent: {}", plist_path.display());
        return Ok(());
    }

    #[allow(unreachable_code)]
    Ok(())
}

fn uninstall_service(data_dir: &Path) -> Result<()> {
    let _ = stop_service(data_dir);
    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = dirs::data_dir() {
            let vbs_path = appdata
                .join("Microsoft/Windows/Start Menu/Programs/Startup/BrainRustServer.vbs");
            if vbs_path.exists() {
                std::fs::remove_file(&vbs_path)?;
                println!("Removed Windows startup launcher: {}", vbs_path.display());
            } else {
                println!("No Windows startup launcher found.");
            }
        }
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("systemctl")
            .args(["--user", "disable", "--now", "brainrust.service"])
            .status();
        if let Some(home) = dirs::home_dir() {
            let p = home.join(".config/systemd/user/brainrust.service");
            if p.exists() {
                std::fs::remove_file(&p)?;
                let _ = Command::new("systemctl").args(["--user", "daemon-reload"]).status();
                println!("Removed systemd user unit: {}", p.display());
            }
        }
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = dirs::home_dir() {
            let p = home.join("Library/LaunchAgents/io.brainrust.server.plist");
            if p.exists() {
                let _ = Command::new("launchctl")
                    .args(["unload", "-w", p.to_str().unwrap()])
                    .status();
                std::fs::remove_file(&p)?;
                println!("Removed macOS LaunchAgent: {}", p.display());
            }
        }
        return Ok(());
    }
    #[allow(unreachable_code)]
    Ok(())
}

pub fn start_service(data_dir: &Path) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let exe = std::env::current_exe().context("Could not resolve brainrust binary path")?;
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        const DETACHED_PROCESS: u32 = 0x00000008;
        Command::new(&exe)
            .arg("--data-dir")
            .arg(data_dir)
            .args([
                "serve",
                "--http",
                "--host",
                &cfg.http_host,
                "--port",
                &cfg.http_port.to_string(),
            ])
            .creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS)
            .spawn()
            .context("Failed to launch background brainrust server process")?;
        println!(
            "Started BrainRust background HTTP/MCP server on {}:{} (Web GUI: http://127.0.0.1:{}/)",
            cfg.http_host, cfg.http_port, cfg.http_port
        );
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        let st = Command::new("systemctl")
            .args(["--user", "start", "brainrust.service"])
            .status();
        if matches!(st, Ok(s) if s.success()) {
            println!("Started systemd service brainrust.service.");
            return Ok(());
        }
        anyhow::bail!("Run `brainrust service install` first or use `brainrust serve --http`.");
    }
    #[cfg(target_os = "macos")]
    {
        let home = dirs::home_dir().context("No home dir")?;
        let p = home.join("Library/LaunchAgents/io.brainrust.server.plist");
        let st = Command::new("launchctl")
            .args(["load", "-w", p.to_str().unwrap_or("")])
            .status();
        if matches!(st, Ok(s) if s.success()) {
            println!("Started macOS LaunchAgent io.brainrust.server.");
            return Ok(());
        }
        anyhow::bail!("Run `brainrust service install` first or use `brainrust serve --http`.");
    }
    #[allow(unreachable_code)]
    Ok(())
}

fn stop_service(_data_dir: &Path) -> Result<()> {
    #[cfg(target_os = "windows")]
    {
        let ps_cmd = "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'brainrust.exe' -and $_.CommandLine -like '*serve*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }";
        let st = Command::new("powershell")
            .args(["-NoProfile", "-Command", ps_cmd])
            .status()
            .context("Failed to stop background brainrust server")?;
        if st.success() {
            println!("Stopped background BrainRust serve process(es).");
        }
        return Ok(());
    }
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("systemctl")
            .args(["--user", "stop", "brainrust.service"])
            .status();
        println!("Stopped systemd service brainrust.service.");
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = dirs::home_dir() {
            let p = home.join("Library/LaunchAgents/io.brainrust.server.plist");
            let _ = Command::new("launchctl")
                .args(["unload", p.to_str().unwrap_or("")])
                .status();
        }
        println!("Stopped macOS LaunchAgent io.brainrust.server.");
        return Ok(());
    }
    #[allow(unreachable_code)]
    Ok(())
}

fn status_service(data_dir: &Path) -> Result<()> {
    let cfg = BrainRustConfig::load_or_default(data_dir)?;
    let reachable = std::net::TcpStream::connect_timeout(
        &format!("127.0.0.1:{}", cfg.http_port)
            .parse()
            .unwrap(),
        std::time::Duration::from_millis(400),
    )
    .is_ok();
    println!("BrainRust HTTP port {}: {}", cfg.http_port, if reachable { "LISTENING" } else { "STOPPED" });
    #[cfg(target_os = "windows")]
    if let Some(appdata) = dirs::data_dir() {
        let vbs = appdata.join("Microsoft/Windows/Start Menu/Programs/Startup/BrainRustServer.vbs");
        println!("Windows Startup VBS:  {} ({})", vbs.display(), if vbs.exists() { "installed" } else { "not installed" });
    }
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("systemctl")
            .args(["--user", "status", "brainrust.service", "--no-pager"])
            .status();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("launchctl").args(["list", "io.brainrust.server"]).status();
    }
    Ok(())
}

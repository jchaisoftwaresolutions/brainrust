use std::io::{self, IsTerminal, Write};

use anyhow::{bail, Result};
use zeroize::Zeroizing;

pub fn is_interactive_terminal() -> bool {
    io::stdin().is_terminal() && io::stdout().is_terminal()
}

/// Prompt a human user on an interactive terminal with a visible single-line answer.
pub fn prompt_line(prompt: &str) -> Result<String> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut buf = String::new();
    io::stdin().read_line(&mut buf)?;
    Ok(buf.trim().to_string())
}

/// Read a secret passphrase from an interactive controlling terminal with echo disabled.
///
/// Fails closed if stdin is not a real interactive TTY so co-located automated agents/bots
/// cannot pipe or script `brainrust unlock`.
pub fn prompt_passphrase_tty(prompt: &str) -> Result<Zeroizing<String>> {
    #[cfg(windows)]
    {
        if !io::stdin().is_terminal() {
            bail!(
                "Interactive terminal (TTY) required for Break-Glass passphrase verification (piped stdin is rejected)."
            );
        }

        const STD_INPUT_HANDLE: u32 = -10i32 as u32;
        const ENABLE_ECHO_INPUT: u32 = 0x0004;

        #[link(name = "kernel32")]
        extern "system" {
            fn GetStdHandle(nStdHandle: u32) -> *mut core::ffi::c_void;
            fn GetConsoleMode(hConsoleHandle: *mut core::ffi::c_void, lpMode: *mut u32) -> i32;
            fn SetConsoleMode(hConsoleHandle: *mut core::ffi::c_void, dwMode: u32) -> i32;
        }

        struct ConsoleEchoGuard {
            handle: *mut core::ffi::c_void,
            original_mode: u32,
        }
        impl Drop for ConsoleEchoGuard {
            fn drop(&mut self) {
                unsafe {
                    let _ = SetConsoleMode(self.handle, self.original_mode);
                }
            }
        }

        let handle = unsafe { GetStdHandle(STD_INPUT_HANDLE) };
        let mut mode: u32 = 0;
        let ok = unsafe { GetConsoleMode(handle, &mut mode) };
        if ok == 0 {
            bail!(
                "Failed to acquire Windows console mode for non-echo Break-Glass passphrase prompt."
            );
        }
        let _guard = ConsoleEchoGuard {
            handle,
            original_mode: mode,
        };
        if unsafe { SetConsoleMode(handle, mode & !ENABLE_ECHO_INPUT) } == 0 {
            bail!("Failed to disable console echo for Break-Glass passphrase prompt.");
        }

        eprint!("{prompt}");
        io::stderr().flush()?;
        let mut line = Zeroizing::new(String::new());
        io::stdin().read_line(&mut line)?;
        eprintln!();
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]).to_string();
        Ok(Zeroizing::new(trimmed))
    }

    #[cfg(unix)]
    {
        use anyhow::Context;
        use std::fs::OpenOptions;
        use std::io::{BufRead, BufReader};
        use std::process::Command;

        if !io::stdin().is_terminal() {
            bail!(
                "Interactive terminal (TTY) required for Break-Glass passphrase verification (piped stdin is rejected)."
            );
        }

        let mut tty_write = OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/tty")
            .context("Failed to open /dev/tty for interactive Break-Glass passphrase prompt")?;

        let tty_for_stty = tty_write.try_clone()?;
        let status = Command::new("stty")
            .arg("-echo")
            .stdin(tty_for_stty)
            .status()
            .context("Failed to disable terminal echo via stty")?;
        if !status.success() {
            bail!("stty -echo returned non-zero status");
        }

        struct SttyEchoGuard;
        impl Drop for SttyEchoGuard {
            fn drop(&mut self) {
                if let Ok(tty) = OpenOptions::new().read(true).write(true).open("/dev/tty") {
                    let _ = Command::new("stty").arg("echo").stdin(tty).status();
                }
            }
        }
        let _guard = SttyEchoGuard;

        write!(tty_write, "{prompt}")?;
        tty_write.flush()?;

        let tty_read = OpenOptions::new().read(true).open("/dev/tty")?;
        let mut reader = BufReader::new(tty_read);
        let mut line = Zeroizing::new(String::new());
        reader.read_line(&mut line)?;
        writeln!(tty_write)?;
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]).to_string();
        Ok(Zeroizing::new(trimmed))
    }
}

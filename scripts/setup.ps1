<#
.SYNOPSIS
    Turnkey Windows installer & background service setup for BrainRust.
.DESCRIPTION
    Downloads the prebuilt brainrust-windows-x86_64.exe from GitHub Releases when available
    (or builds from source with -FromSource using Rust/Cargo 1.89+), installs it to
    $env:LOCALAPPDATA\BrainRust\bin (adding it to User PATH), initializes the 3 standard vaults
    (`personal`, `shared`, `breakglass`), and configures the hidden background OS service.
#>
[CmdletBinding()]
param(
    [switch]$LocalOnly,
    [switch]$SkipModels,
    [switch]$NoService,
    [switch]$SkipClients,
    [switch]$FromSource,
    [switch]$NonInteractive,
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$InstallBinDir = Join-Path $env:LOCALAPPDATA "BrainRust\bin"
$DestExe = Join-Path $InstallBinDir "brainrust.exe"
$ReleaseAssetUrl = "https://github.com/jchaisoftwaresolutions/brainrust/releases/latest/download/brainrust-windows-x86_64.exe"
$MinRustMinor = 89

if (Test-Path "$env:USERPROFILE\.cargo\bin") {
    $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
}

function Test-RustMeetsMsrv {
    $rustcCmd = Get-Command rustc -ErrorAction SilentlyContinue
    if (-not $rustcCmd) { return $false }
    $out = (& rustc --version 2>$null)
    if ($out -match 'rustc\s+(\d+)\.(\d+)\.') {
        $maj = [int]$Matches[1]
        $min = [int]$Matches[2]
        return ($maj -gt 1) -or ($maj -eq 1 -and $min -ge $MinRustMinor)
    }
    return $false
}

function Stop-InstalledBrainRust {
    Get-Process -Name "brainrust" -ErrorAction SilentlyContinue | Where-Object {
        $_.Path -eq $DestExe
    } | ForEach-Object {
        Write-Host "==> Stopping running installed brainrust.exe (PID $($_.Id)) before upgrade..." -ForegroundColor Yellow
        Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
    }
}

New-Item -ItemType Directory -Force -Path $InstallBinDir | Out-Null
$ReleaseExe = Join-Path $RepoRoot "target\release\brainrust.exe"
$Installed = $false

if (-not $FromSource -and -not (Test-Path $ReleaseExe)) {
    Write-Host "==> Checking for prebuilt Windows release binary..." -ForegroundColor Cyan
    $TmpExe = "$DestExe.tmp"
    try {
        Invoke-WebRequest -Uri $ReleaseAssetUrl -OutFile $TmpExe -UseBasicParsing -ErrorAction Stop
        Stop-InstalledBrainRust
        Move-Item -Force $TmpExe $DestExe
        $Installed = $true
        Write-Host "==> Installed prebuilt $DestExe" -ForegroundColor Green
    } catch {
        Remove-Item -Force -ErrorAction SilentlyContinue $TmpExe
        Write-Host "    Prebuilt binary not available yet; falling back to building from source." -ForegroundColor Yellow
    }
}

if (-not $Installed) {
    if (-not $FromSource -and (Test-Path $ReleaseExe)) {
        Stop-InstalledBrainRust
        Copy-Item -Force $ReleaseExe $DestExe
    } else {
        if (-not (Test-RustMeetsMsrv)) {
            Write-Host ""
            Write-Host "BrainRust requires Rust / Cargo >= 1.$MinRustMinor (for Cargo.lock v4 and crate MSRV)." -ForegroundColor Yellow
            Write-Host "Note: 'cargo update' only updates crate dependencies, NOT Cargo itself." -ForegroundColor Yellow
            if (Get-Command rustup -ErrorAction SilentlyContinue) {
                Write-Host "==> Updating Rust toolchain via rustup..." -ForegroundColor Cyan
                rustup update stable
                if ($LASTEXITCODE -ne 0) { throw "rustup update stable failed" }
                rustup default stable
            } else {
                throw "Please install/update Rust via rustup (https://win.rustup.rs/x86_64 or 'winget install Rustlang.Rustup') so 'rustc --version' is >= 1.$MinRustMinor, then re-run scripts\setup.ps1."
            }
            if (-not (Test-RustMeetsMsrv)) {
                throw "rustc is still older than 1.$MinRustMinor after rustup update. Ensure $env:USERPROFILE\.cargo\bin is first on PATH."
            }
        }

        Write-Host "==> Building BrainRust single binary with $(cargo --version)..." -ForegroundColor Cyan
        Push-Location $RepoRoot
        try {
            cargo build --release --bin brainrust
            if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
        } finally {
            Pop-Location
        }
        Stop-InstalledBrainRust
        Copy-Item -Force $ReleaseExe $DestExe
    }
}

$UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if (-not ($UserPath -split ";" | Where-Object { $_ -eq $InstallBinDir })) {
    $NewPath = if ([string]::IsNullOrWhiteSpace($UserPath)) { $InstallBinDir } else { "$InstallBinDir;$UserPath" }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    $env:PATH = "$InstallBinDir;$env:PATH"
    Write-Host "==> Added $InstallBinDir to User PATH." -ForegroundColor Green
}

$SetupArgs = @("setup", "--port", "$Port")
if (-not $LocalOnly) { $SetupArgs += "--lan" }
if (-not $NoService) { $SetupArgs += "--service" }
if ($SkipModels) { $SetupArgs += "--skip-models" }
if (-not $SkipClients) { $SetupArgs += "--install-clients" }
if ($NonInteractive) { $SetupArgs += "--non-interactive" }

Write-Host "==> Running: brainrust $($SetupArgs -join ' ')" -ForegroundColor Cyan
& $DestExe @SetupArgs
if ($LASTEXITCODE -ne 0) { throw "brainrust setup failed" }

Write-Host "`nBrainRust setup complete! Open the local Web GUI URL printed above to inspect vaults or configure Open WebUI." -ForegroundColor Green

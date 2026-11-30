<#
.SYNOPSIS
    Turnkey Windows installer & background service setup for BrainRust.
.DESCRIPTION
    Builds the single-binary `brainrust.exe` (or uses an existing binary), installs it to
    $env:LOCALAPPDATA\BrainRust\bin (and adds to user PATH), runs `brainrust setup`, creates the
    3 standard encrypted vaults (`personal`, `shared`, `breakglass`), and configures BrainRust
    to run automatically as a hidden background service.
#>
[CmdletBinding()]
param(
    [switch]$LocalOnly,
    [switch]$SkipModels,
    [switch]$NoService,
    [switch]$SkipClients,
    [int]$Port = 8765
)

$ErrorActionPreference = "Stop"
$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
$InstallBinDir = Join-Path $env:LOCALAPPDATA "BrainRust\bin"
$DestExe = Join-Path $InstallBinDir "brainrust.exe"

if (Test-Path "$env:USERPROFILE\.cargo\bin") {
    $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
}

Write-Host "==> Preparing BrainRust single binary..." -ForegroundColor Cyan
$ReleaseExe = Join-Path $RepoRoot "target\release\brainrust.exe"
if (-not (Test-Path $ReleaseExe)) {
    Push-Location $RepoRoot
    try {
        cargo build --release --bin brainrust
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }
    } finally {
        Pop-Location
    }
}

New-Item -ItemType Directory -Force -Path $InstallBinDir | Out-Null
Get-Process -Name "brainrust" -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -eq $DestExe
} | ForEach-Object {
    Write-Host "==> Stopping running installed brainrust.exe (PID $($_.Id)) before upgrade..." -ForegroundColor Yellow
    Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
}
Copy-Item -Force $ReleaseExe $DestExe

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

Write-Host "==> Running: brainrust $($SetupArgs -join ' ')" -ForegroundColor Cyan
& $DestExe @SetupArgs
if ($LASTEXITCODE -ne 0) { throw "brainrust setup failed" }

Write-Host "`nBrainRust setup complete! Open the local Web GUI URL printed above to inspect vaults or configure Open WebUI." -ForegroundColor Green

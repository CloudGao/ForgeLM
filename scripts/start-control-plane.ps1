param(
    [string]$InstanceRoot = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [int]$Port = 8100
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $Root
$InstanceRoot = (Resolve-Path -LiteralPath $InstanceRoot).Path
$Python = Join-Path $InstanceRoot "runtime/platform/Scripts/python.exe"
$env:LLM_PLATFORM_DUCKLAKE_ROOT = Join-Path $InstanceRoot "lake"
$env:LLM_PLATFORM_DUCKLAKE_EXTENSIONS = Join-Path $InstanceRoot "runtime/windows-msvc-x64"
$env:LLM_PLATFORM_STORAGE_ROOT = Join-Path $InstanceRoot "storage"
$env:LLM_PLATFORM_CONTROL_PLANE_SUPERVISOR_DIR = Join-Path $InstanceRoot "supervisor"
$env:LLM_PLATFORM_API_HOST = "127.0.0.1"
$env:LLM_PLATFORM_API_PORT = "$Port"
$env:PYTHONNOUSERSITE = "1"
$env:TEMP = Join-Path $InstanceRoot "tmp"
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$env:PYTHONPATH = "$Root/apps/api;$Root/apps/worker;$Root/packages"
foreach ($path in @($Python, $env:LLM_PLATFORM_DUCKLAKE_EXTENSIONS, $env:LLM_PLATFORM_DUCKLAKE_ROOT)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing ForgeLM V2 runtime path: $path" }
}
if (-not (Test-Path -LiteralPath "apps/web/dist-v2/index.html")) {
    pnpm.cmd run build:web
    if ($LASTEXITCODE -ne 0) { throw "V2 web build failed" }
}
& $Python -s -m llm_platform.supervisor
exit $LASTEXITCODE

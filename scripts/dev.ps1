$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Run scripts/setup.ps1 first."
}

$ApiHost = if ($env:LLM_PLATFORM_API_HOST) { $env:LLM_PLATFORM_API_HOST } else { "127.0.0.1" }
if (-not $env:LLM_PLATFORM_API_PORT) { $env:LLM_PLATFORM_API_PORT = "8100" }
if (-not $env:LLM_PLATFORM_DUCKLAKE_ROOT) { throw "Set LLM_PLATFORM_DUCKLAKE_ROOT to the independent V2 lake." }
$WebHost = if ($env:LLM_PLATFORM_WEB_HOST) { $env:LLM_PLATFORM_WEB_HOST } else { "127.0.0.1" }
if (-not $env:LLM_PLATFORM_WORKER_RELEASE_ROOT) {
    $env:LLM_PLATFORM_WORKER_RELEASE_ROOT = Join-Path $Root ".llm-platform\releases"
}

$Api = Start-Process `
    -FilePath ".venv\Scripts\python.exe" `
    -ArgumentList "-m", "llm_platform.main" `
    -WorkingDirectory $Root `
    -WindowStyle Hidden `
    -PassThru
try {
    Write-Host "ForgeLM web development server is starting on ${WebHost}:5174." -ForegroundColor Cyan
    pnpm run dev:web -- --host $WebHost
}
finally {
    foreach ($Process in @($Api)) {
        if ($Process -and -not $Process.HasExited) {
            # A Windows venv launcher can have a separate Python API child.
            if ($PSVersionTable.PSVersion.Major -ge 7) {
                $Process.Kill($true)
            } else {
                taskkill.exe /PID $Process.Id /T /F | Out-Null
            }
            $Process.WaitForExit()
        }
    }
}

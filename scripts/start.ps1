param(
    [string]$InstanceRoot = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [int]$Port = 8100
)
$ErrorActionPreference = "Stop"
& (Join-Path $PSScriptRoot "start-control-plane.ps1") -InstanceRoot $InstanceRoot -Port $Port
exit $LASTEXITCODE

[CmdletBinding()]
param(
    [string]$BindHost = '127.0.0.1',
    [int]$Port = 5173
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$FrontendRoot = Join-Path $ProjectRoot 'frontend'

if (-not (Test-Path -LiteralPath (Join-Path $FrontendRoot 'package.json') -PathType Leaf)) {
    throw "Frontend package.json was not found at $FrontendRoot"
}

Write-Host "FraudShift frontend: http://$BindHost`:$Port/" -ForegroundColor Cyan
Push-Location $FrontendRoot
try {
    & npm.cmd run dev -- --host $BindHost --port $Port
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

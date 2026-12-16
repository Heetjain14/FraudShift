[CmdletBinding()]
param(
    [string]$BindHost = '127.0.0.1',
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$TokenPath = Join-Path $ProjectRoot 'local\fraudshift-analyst-token.txt'

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Existing virtual environment was not found at $Python"
}

$tokenDirectory = Split-Path -Parent $TokenPath
if (-not (Test-Path -LiteralPath $tokenDirectory -PathType Container)) {
    New-Item -ItemType Directory -Path $tokenDirectory -Force | Out-Null
}

if (Test-Path -LiteralPath $TokenPath -PathType Leaf) {
    $token = (Get-Content -LiteralPath $TokenPath -Raw).Trim()
} else {
    $bytes = New-Object byte[] 32
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    $token = 'FraudShiftLocalAnalyst-' + [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+','-').Replace('/','_')
    Set-Content -LiteralPath $TokenPath -Value $token -Encoding ascii -NoNewline
}

if ($token -notmatch '^FraudShiftLocalAnalyst-[A-Za-z0-9_-]{40,}$') {
    throw "The local analyst token file is invalid: $TokenPath"
}

$env:PYTHONPATH = Join-Path $ProjectRoot 'src'
$env:FRAUDSHIFT_API_TOKENS = (@{ $token = @{ actor = 'local-test-analyst'; role = 'analyst' } } | ConvertTo-Json -Compress)
$env:FRAUDSHIFT_CORS_ORIGINS = 'http://127.0.0.1:5173,http://localhost:5173'

Write-Host "FraudShift backend: http://$BindHost`:$Port" -ForegroundColor Cyan
Write-Host "Temporary analyst token (copy into Session Access): $token" -ForegroundColor Yellow
Write-Host "Token file: $TokenPath (Git-ignored)" -ForegroundColor DarkGray

Push-Location $ProjectRoot
try {
    & $Python -B -m uvicorn fraudshift.api:app --app-dir src --host $BindHost --port $Port
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

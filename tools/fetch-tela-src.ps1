# Fetch the tela source files we need, serially.
#
# github.com's git endpoint resets mid-transfer here, and curl --parallel trips the same
# TLS failure, but plain single requests to raw.githubusercontent.com work. The partial
# clone in reference/tela-src already holds the commit + tree objects, so `git ls-tree`
# gives the authoritative file list.
#
# Resumable: files that already exist with a non-trivial size are skipped.
#
# Usage: pwsh -File tools/fetch-tela-src.ps1

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'

$root = Split-Path $PSScriptRoot -Parent
$repo = Join-Path $root 'reference\tela-src'
$out = Join-Path $root 'reference\tela'
$commit = 'c5fb5a0a4b0a7292051df693cced95da436997f8'
$base = "https://raw.githubusercontent.com/sfumato-ai/tela/$commit"

Push-Location $repo
$all = git ls-tree -r --name-only HEAD
Pop-Location

$want = $all | Where-Object {
    $_ -match '^native/(src|include)/' -or
    $_ -match '^docs/.*\.md$' -or
    $_ -match '^skills/' -or
    $_ -match '^native/(CMakeLists\.txt|CMakePresets\.json|README\.md)$'
}
Write-Output "total in tree: $($all.Count), selected: $($want.Count)"

$done = 0
$skipped = 0
$failed = @()

foreach ($rel in $want) {
    $dest = Join-Path $out ($rel -replace '/', '\')
    if (Test-Path $dest) {
        $head = Get-Content $dest -TotalCount 1 -ErrorAction SilentlyContinue
        if (-not ($head -match 'Couldn''t find|404')) { $skipped++; continue }
    }
    $dir = Split-Path -Parent $dest
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }

    $ok = $false
    for ($attempt = 1; $attempt -le 4 -and -not $ok; $attempt++) {
        try {
            Invoke-WebRequest -Uri "$base/$rel" -UseBasicParsing -TimeoutSec 40 -OutFile $dest
            $head = Get-Content $dest -TotalCount 1 -ErrorAction SilentlyContinue
            if ((Get-Item $dest).Length -gt 64 -and -not ($head -match 'Couldn''t find|404')) {
                $ok = $true
            } else {
                Remove-Item $dest -Force -ErrorAction SilentlyContinue
            }
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if ($ok) { $done++ } else { $failed += $rel }
}

Write-Output "downloaded=$done skipped=$skipped failed=$($failed.Count)"
if ($failed.Count -gt 0) {
    Write-Output "failed list (first 10):"
    $failed | Select-Object -First 10 | ForEach-Object { Write-Output "  $_" }
}


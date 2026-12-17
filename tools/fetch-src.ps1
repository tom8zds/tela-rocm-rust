param(
    [Parameter(Mandatory = $true)][string]$Repo,   # e.g. sfumato-ai/tela
    [Parameter(Mandatory = $true)][string]$OutDir,
    [string]$Ref = 'main'
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$flat = Invoke-RestMethod -Uri "https://data.jsdelivr.com/v1/package/gh/$Repo@$Ref/flat" -TimeoutSec 120
$exts = @('.cu', '.cuh', '.cpp', '.cc', '.c', '.h', '.hpp', '.py', '.rs', '.txt', '.md', '.json', '.cmake', '.toml', '.ps1', '.sh', '.yml', '.yaml', '.cfg', '.ini', '.jsonc')
$files = $flat.files | Where-Object { $exts -contains [IO.Path]::GetExtension($_.name).ToLower() }

Write-Output "repo=$Repo ref=$Ref entries=$($flat.files.Count) selected=$($files.Count)"

$base = "https://cdn.jsdelivr.net/gh/$Repo@$Ref"
$cfgLines = New-Object System.Collections.Generic.List[string]
foreach ($f in $files) {
    $rel = $f.name.TrimStart('/')
    $dest = Join-Path $OutDir ($rel -replace '/', '\')
    $dir = Split-Path -Parent $dest
    if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    $cfgLines.Add("url = `"$base/$rel`"")
    $cfgLines.Add("output = `"$($dest -replace '\\', '/')`"")
    $cfgLines.Add('silent')
    $cfgLines.Add('show-error')
}

$cfgPath = Join-Path $env:TEMP ("jsd-" + [guid]::NewGuid().ToString('N') + '.cfg')
$cfgLines | Set-Content -Path $cfgPath -Encoding ascii

& curl.exe --parallel --parallel-max 16 --retry 4 --retry-delay 2 --connect-timeout 30 --max-time 600 --config $cfgPath
$code = $LASTEXITCODE
Remove-Item $cfgPath -Force -ErrorAction SilentlyContinue

$got = Get-ChildItem $OutDir -Recurse -File -ErrorAction SilentlyContinue
Write-Output ("curl_exit=$code downloaded_files=" + $got.Count + " total_MB=" + [math]::Round((($got | Measure-Object Length -Sum).Sum / 1MB), 1))

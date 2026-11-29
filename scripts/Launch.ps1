param([string]$GameRoot = 'D:\Games\Virt_A_Mate', [switch]$HelperOnly)
$ErrorActionPreference = 'Stop'
$GameRoot = (Resolve-Path -LiteralPath $GameRoot).ProviderPath
if (!(Test-Path -LiteralPath (Join-Path $GameRoot 'VaM.exe') -PathType Leaf)) { throw 'VaM.exe not found' }
$root = Split-Path -Parent $PSScriptRoot
$python = (Get-Command python -ErrorAction Stop).Source
$pythonw = Join-Path (Split-Path -Parent $python) 'pythonw.exe'
if (!(Test-Path -LiteralPath $pythonw)) { $pythonw = $python }
$env:PYTHONPATH = "$(Join-Path $root 'runtime\site');$root"
$descriptor = Join-Path $GameRoot 'Saves\PluginData\VaMAutoFace\bridge.json'
$connected = $false
$applicationVersion = & $python -c "from autoface import __version__; print(__version__)"
if ($LASTEXITCODE -ne 0 -or !$applicationVersion) { throw '无法读取辅助程序版本。' }
try {
    $bridge = Get-Content -LiteralPath $descriptor -Raw | ConvertFrom-Json
    $health = Invoke-RestMethod -Uri "$($bridge.url)/v1/health" -Headers @{Authorization="Bearer $($bridge.token)"} -TimeoutSec 3
    $connected = $health.version -eq 1
} catch { }
if ($connected -and $health.application_version -ne $applicationVersion) { throw '辅助程序版本不匹配，请先关闭旧辅助程序后重启。' }
if (!$connected) {
    Start-Process -FilePath $pythonw -ArgumentList @('-m','autoface.server','--game',('"' + $GameRoot + '"'),'--runtime',('"' + (Join-Path $root 'runtime') + '"')) -WorkingDirectory $root -WindowStyle Hidden
    for ($i=0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 250
        try {
            $bridge = Get-Content -LiteralPath $descriptor -Raw | ConvertFrom-Json
            $health = Invoke-RestMethod -Uri "$($bridge.url)/v1/health" -Headers @{Authorization="Bearer $($bridge.token)"} -TimeoutSec 2
            if ($health.version -eq 1 -and $health.application_version -eq $applicationVersion) { $connected=$true; break }
        } catch { }
    }
}
if (!$connected) { throw '辅助程序启动失败。请先运行 scripts\Install.ps1。' }
if (!$HelperOnly -and !(Get-Process -Name VaM -ErrorAction SilentlyContinue)) {
    Start-Process -FilePath (Join-Path $GameRoot 'VaM.exe') -ArgumentList @('-vrmode','None') -WorkingDirectory $GameRoot -WindowStyle Normal
}

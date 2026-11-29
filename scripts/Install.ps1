param([string]$GameRoot = 'D:\Games\Virt_A_Mate')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$GameRoot = (Resolve-Path -LiteralPath $GameRoot).ProviderPath
if (!(Test-Path -LiteralPath (Join-Path $GameRoot 'VaM.exe') -PathType Leaf)) { throw 'VaM.exe not found' }
$python = (Get-Command python -ErrorAction Stop).Source
$env:PYTHONPATH = "$(Join-Path $root 'runtime\site');$root"
& $python "$PSScriptRoot\install_dependencies.py"
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
& $python -c "from autoface.images import codecs; available = codecs(); print(available); raise SystemExit(not all(available.values()))"
if ($LASTEXITCODE -ne 0) { throw 'Image codec verification failed' }

$target = Join-Path $GameRoot 'Custom\Scripts\VaMAutoFace'
$work = Join-Path $GameRoot 'Saves\PluginData\VaMAutoFace'
New-Item -ItemType Directory -Force -Path $target,(Join-Path $work 'sessions'),(Join-Path $GameRoot 'Custom\Atom\Person\Appearance\VaMAutoFace') | Out-Null
Get-ChildItem -LiteralPath (Join-Path $root 'plugin') -File | Where-Object { $_.Extension -in '.cs', '.cslist' } | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $target -Force }
foreach ($document in @('README.md', 'VALIDATION.md', 'LICENSE')) {
    Copy-Item -LiteralPath (Join-Path $root $document) -Destination (Join-Path $target $document) -Force
}

# Keep the entry point ASCII while retaining Unicode paths in the installed PowerShell shim.
$launchScript = (Join-Path $PSScriptRoot 'Launch.ps1').Replace("'", "''")
$shim = @"
param([switch]`$HelperOnly)
`$ErrorActionPreference = 'Stop'
`$game = (Resolve-Path -LiteralPath (Join-Path `$PSScriptRoot '..\..\..')).ProviderPath
& '$launchScript' -GameRoot `$game -HelperOnly:`$HelperOnly
"@
[IO.File]::WriteAllText((Join-Path $work 'LaunchInstalled.ps1'), $shim, [Text.UTF8Encoding]::new($true))
$launcher = @"
@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0Saves\PluginData\VaMAutoFace\LaunchInstalled.ps1" %*
if errorlevel 1 pause
"@
[IO.File]::WriteAllText((Join-Path $GameRoot '启动照片捏脸.cmd'), ($launcher.Replace("`r`n", "`n").Replace("`n", "`r`n") + "`r`n"), [Text.Encoding]::ASCII)
Write-Host "Installed: $target"

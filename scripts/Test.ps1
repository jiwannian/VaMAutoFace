param([switch]$Full, [string]$GameRoot = 'D:\Games\Virt_A_Mate')
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = "$(Join-Path $root 'runtime\site');$root"
Push-Location $root
try {
    $selected = @('tests/test_geometry_hair_textures.py','tests/test_optimization_v2.py','tests/test_plugin_boundaries.py','tests/test_providers.py','tests/test_server_jobs.py','tests/test_hair_library.py','tests/test_generation_modes.py','tests/test_face_refinement.py','tests/test_eyelid_depth.py','tests/test_occlusion_completion.py','tests/test_brow_templates.py')
    if ($Full) { $selected = @('tests') }
    python -m pytest @selected -q
    if ($LASTEXITCODE -ne 0) { throw 'Python tests failed' }
    $managed = Join-Path (Resolve-Path -LiteralPath $GameRoot).ProviderPath 'VaM_Data\Managed'
    $compiler = 'C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe'
    $references = @("$managed\Assembly-CSharp.dll", "$managed\UnityEngine.dll", "$managed\UnityEngine.UI.dll") + @(Get-ChildItem -LiteralPath $managed -Filter 'UnityEngine.*Module.dll' | Select-Object -ExpandProperty FullName)
    New-Item -ItemType Directory -Force -Path "$root\build" | Out-Null
    $arguments = @('/nologo','/target:library','/langversion:5',"/out:$root\build\VaMAutoFace.dll") + @($references | ForEach-Object { '/reference:' + $_ }) + @(Get-ChildItem -LiteralPath "$root\plugin" -Filter '*.cs' | Select-Object -ExpandProperty FullName)
    & $compiler @arguments
    if ($LASTEXITCODE -ne 0) { throw 'VaM script compile check failed' }
} finally { Pop-Location }

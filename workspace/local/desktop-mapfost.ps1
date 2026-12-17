# SEM-FASTGym: build the MAPFoSt tables on a second Windows PC (CPU only).
# Copy just this file over, then run:
#   powershell -ExecutionPolicy Bypass -File .\desktop-mapfost.ps1
# It downloads the public code (GitHub) and dataset (Zenodo, 2.7 GB) itself.
# Safe to stop with Ctrl+C and run again: finished volumes are skipped.
# Result: mapfost_results.zip next to this script. Copy that back to the laptop.
param(
    [string]$Work = "$env:USERPROFILE\fastgym-work",
    [int]$Workers = [Math]::Max(1, [Environment]::ProcessorCount - 1)
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$commit = '95d5048c8623050ba747a8a16940952c23c87350'
$repo = Join-Path $Work "SEM-FASTGym-$commit"
$py = Join-Path $Work 'venv\Scripts\python.exe'
$zipOut = Join-Path $PSScriptRoot 'mapfost_results.zip'

function Invoke-Step([string]$Name, [string]$Exe, [string[]]$StepArgs) {
    Write-Host "`n=== $Name  ($(Get-Date -Format t))" -ForegroundColor Cyan
    & $Exe @StepArgs
    if ($LASTEXITCODE -ne 0) { throw "$Name failed with exit code $LASTEXITCODE" }
}

New-Item -ItemType Directory -Force $Work | Out-Null
$free = (Get-Item $Work).PSDrive.Free / 1GB
Write-Host ("{0} workers, {1:N0} GB free" -f $Workers, $free)
if ($free -lt 25 -and -not (Test-Path (Join-Path $repo 'outputs'))) {
    throw 'Needs about 25 GB free. Pass -Work D:\somewhere to use another drive.'
}

if (!(Test-Path $repo)) {
    Write-Host 'Downloading the code...'
    $codeZip = Join-Path $Work 'code.zip'
    Invoke-WebRequest "https://github.com/zzy-kevin/SEM-FASTGym/archive/$commit.zip" -OutFile $codeZip -UseBasicParsing
    Expand-Archive $codeZip -DestinationPath $Work
}

$uv = (Get-Command uv -ErrorAction SilentlyContinue).Source
if (!$uv) { $uv = Join-Path $Work 'uv\uv.exe' }
if (!(Test-Path $uv)) {
    Write-Host 'Downloading uv (Python installer) from its GitHub releases...'
    $uvZip = Join-Path $Work 'uv.zip'
    Invoke-WebRequest 'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip' -OutFile $uvZip -UseBasicParsing
    Expand-Archive $uvZip -DestinationPath (Join-Path $Work 'uv') -Force
}

$marker = Join-Path $Work 'env.ok'
if (!(Test-Path $marker)) {
    Invoke-Step 'Create Python 3.12 environment' $uv @('venv', '--clear', '--python', '3.12', (Join-Path $Work 'venv'))
    # mapfost does not declare requests, scikit-image or pillow, so they are listed here.
    Invoke-Step 'Install packages' $uv @('pip', 'install', '--python', $py,
        'numpy==2.5.5', 'scipy==1.18.1', 'opencv-python-headless==5.1.0.95', 'matplotlib==3.11.2',
        'gymnasium==1.4.0', 'mapfost==4.3.1', 'scikit-image==0.26.0', 'requests==2.34.2', 'pillow==13.0.0')
    New-Item -ItemType File $marker | Out-Null
}

foreach ($v in 'OMP', 'MKL', 'OPENBLAS', 'NUMEXPR') { Set-Item "env:${v}_NUM_THREADS" '1' }
$env:PYTHONUNBUFFERED = '1'
$env:MPLBACKEND = 'Agg'
Remove-Item env:PYTHONPATH -ErrorAction SilentlyContinue

Push-Location $repo
try {
    $dataMarker = Join-Path $Work 'dataset.ok'
    if (!(Test-Path $dataMarker)) {
        Invoke-Step 'Download dataset' $py @('scripts/download_dataset.py')
        New-Item -ItemType File $dataMarker | Out-Null
    }

    # MAPFoSt reads only the volume geometry from the open-world tables, so write just that.
    # These files are not measurement tables and are not part of the results.
    $geometry = Join-Path $Work 'geometry.py'
    @'
import os, sys
sys.path.insert(0, os.getcwd())
import numpy as np
from baselines import bench
from sem_fastgym.oob_synth import GridImages
B = bench.active()
B.tables_dir.mkdir(parents=True, exist_ok=True)
grids = B.grids()
assert len(grids) == 40, f"expected 40 volumes, found {len(grids)}"
for g in grids:
    p = B.tables_dir / f"{g}.npz"
    if not p.is_file():
        im = GridImages(B.dataset, g)
        np.savez(p, grid_shape=np.asarray(im.size), margin=B.area_margin,
                 **{f"{a}_vals": np.asarray(v) for a, v in zip("zxy", im.values)})
'@ | Set-Content -Encoding ASCII $geometry
    Invoke-Step 'Write volume geometry' $py @($geometry)
    Invoke-Step 'Render frames (about 12 GB)' $py @('-m', 'baselines.frames_open', '--workers', "$Workers")
    Invoke-Step 'MAPFoSt tables (the long one)' $py @('-m', 'baselines.mapfost_tables', '--workers', "$Workers")

    $tables = Join-Path $repo 'outputs\baselines\tables_mapfost_open'
    $n = @(Get-ChildItem $tables -Filter 'vol_*.npz').Count
    if ($n -ne 40) { throw "Expected 40 MAPFoSt tables, found $n" }
    Compress-Archive -Path $tables -DestinationPath $zipOut -Force
    Write-Host "`nFinished. Copy this back to the laptop: $zipOut" -ForegroundColor Green
}
finally { Pop-Location }

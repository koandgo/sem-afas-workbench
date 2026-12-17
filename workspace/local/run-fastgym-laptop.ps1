param(
    [ValidateRange(1, 8)][int]$Workers = 4,
    [switch]$WaitForExistingTables,
    [switch]$SkipDeepFocus,
    [int]$WaitForPid = 0,
    [ValidateRange(1, 8)][int]$ImitationWorkers = 2,
    # Leave the imitation stages to molab; rerun without this switch to do any missing ones here.
    [switch]$SkipImitation
)

if ($WaitForPid -gt 0) {
    while (Get-Process -Id $WaitForPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 10 }
}

$ErrorActionPreference = 'Stop'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$env:PYTHONUNBUFFERED = '1'
$python = Join-Path $PSScriptRoot '..\.venv\Scripts\python.exe'
Set-Location (Join-Path $PSScriptRoot '..')
$logDir = Join-Path $PWD ('outputs\run-logs\' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$status = Join-Path $logDir 'status.txt'
Set-Content -LiteralPath $status -Value "Benchmark started $(Get-Date -Format o)"

function Invoke-FastGymStage([string]$Stage, [string[]]$CommandArgs) {
    $message = "$(Get-Date -Format o) START $Stage"
    Add-Content -LiteralPath $status -Value $message
    Write-Host $message
    $quoted = $CommandArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
    $proc = Start-Process -FilePath $python -ArgumentList $quoted -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput (Join-Path $logDir "$Stage.log") -RedirectStandardError (Join-Path $logDir "$Stage.err")
    $code = $proc.ExitCode
    $message = "$(Get-Date -Format o) EXIT $Stage $code"
    Add-Content -LiteralPath $status -Value $message
    Write-Host $message
    return ($code -eq 0)
}

if ($WaitForExistingTables) {
    $deadline = (Get-Date).AddHours(2)
    Add-Content -LiteralPath $status -Value 'Waiting for the separately started recorded-image tables.'
    while (!(Test-Path 'outputs\baselines\tables\manifest.json')) {
        if ((Get-Date) -ge $deadline) { throw 'Recorded-image table job did not produce its manifest.' }
        Start-Sleep -Seconds 10
    }
}
if (!(Invoke-FastGymStage 'tables' @('-m','baselines.tables','--workers',"$Workers"))) { exit 1 }
if (!(Invoke-FastGymStage 'open-tables' @('-m','baselines.tables_open','--workers',"$Workers"))) { exit 1 }
$frames = Invoke-FastGymStage 'open-frames' @('-m','baselines.frames_open','--workers',"$Workers")
$median = $false
if ($frames) {
    $median = Invoke-FastGymStage 'median-tables' @('-m','baselines.tables_open','--workers',"$Workers",'--add-median')
}

$classical = @('stop_at_start','random_sampling','coordinate_sweep','hill_climb','quadratic_line_search','nelder_mead','beacon','gpr_exploit','ong1997')
$failed = @()
if (!$median) {
    $classical = $classical | Where-Object { $_ -notin @('coordinate_sweep','ong1997') }
    $failed += 'coordinate sweep and Ong (median-tables)'
}
foreach ($cap in @(50,25)) {
    if (!(Invoke-FastGymStage "classical-$cap" (@('scripts/run_baselines.py','--main-budget',"$cap",'--workers',"$Workers",'--no-plot','--methods') + $classical))) { $failed += "classical-$cap" }
}

if ($SkipImitation) {
    Add-Content -LiteralPath $status -Value 'Imitation stages skipped (-SkipImitation): running on molab.'
} else {
$features = Invoke-FastGymStage 'agent-features' @('scripts/build_feature_tables.py','--workers',"$Workers")
$oob = Invoke-FastGymStage 'agent-boundary' @('scripts/build_oob_tables.py','--margin','3','--workers',"$Workers")
if ($features -and $oob) {
    if (!(Invoke-FastGymStage 'dagger' @('-m','baselines.imitation','--workers',"$ImitationWorkers"))) { $failed += 'dagger' }
    if (Invoke-FastGymStage 'interpolation' @('scripts/precompute_interpolation_tables.py')) {
        if (!(Invoke-FastGymStage 'dagger-augmented' @('-m','baselines.imitation','--workers',"$ImitationWorkers",'--augment'))) { $failed += 'dagger-augmented' }
    } else { $failed += 'dagger-augmented (interpolation)' }
} else { $failed += 'both DAgger baselines (features)' }
}

if ($frames -and (Invoke-FastGymStage 'mapfost-tables' @('-m','baselines.mapfost_tables','--workers',"$Workers"))) {
    foreach ($cap in @(50,25)) {
        if (!(Invoke-FastGymStage "mapfost-$cap" @('scripts/run_baselines.py','--main-budget',"$cap",'--workers',"$Workers",'--no-plot','--methods','mapfost'))) { $failed += "mapfost-$cap" }
    }
} else { $failed += 'mapfost (cache)' }

if ($SkipDeepFocus) {
    Add-Content -LiteralPath $status -Value 'DeepFocus skipped (-SkipDeepFocus).'
} elseif ($frames -and (Invoke-FastGymStage 'deepfocus-training' @('-m','baselines.deepfocus_style','--arms','pair','--steps','1000000'))) {
    foreach ($cap in @(50,25)) {
        if (!(Invoke-FastGymStage "deepfocus-$cap" @('scripts/run_baselines.py','--main-budget',"$cap",'--workers',"$Workers",'--no-plot','--methods','deepfocus_pair'))) { $failed += "deepfocus-$cap" }
    }
} else { $failed += 'deepfocus (training)' }

foreach ($cap in @(50,25)) {
    if (!(Invoke-FastGymStage "comparison-$cap" @('scripts/plot_baselines.py','--budget',"$cap"))) { $failed += "comparison-$cap" }
}
if (!$median) { $failed += 'median-tables' }
Add-Content -LiteralPath $status -Value "Finished $(Get-Date -Format o). Unsuccessful stages: $($failed -join ', ')"
if ($failed.Count -gt 0) { exit 1 }



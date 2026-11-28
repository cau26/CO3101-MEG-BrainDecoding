# Local execution helper for Brain Decoding from MEG
param(
    [ValidateSet("test", "selftest", "download", "run-all", "postprocess", "all")]
    [string]$Stage = "test",
    [int]$TrainRuns = 30,
    [string]$Device = "auto",
    [string]$DataDir = "data/LibriBrain",
    [string]$ResultsDir = "results",
    [string]$FiguresDir = "figures"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$VenvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$Py = if (Test-Path $VenvPy) { $VenvPy } else { "python" }

function Run-Tests {
    Write-Host "=== Running unit tests ===" -ForegroundColor Cyan
    & $Py -m pytest
}

function Run-SelfTest {
    Write-Host "=== Running synthetic selftest ===" -ForegroundColor Cyan
    & $Py src/meg_pipeline.py selftest --max-epochs 4 --device $Device
}

function Run-Download {
    Write-Host "=== Downloading LibriBrain ($TrainRuns train runs) ===" -ForegroundColor Cyan
    & $Py src/meg_pipeline.py download --data $DataDir --train-runs $TrainRuns
}

function Run-Experiments {
    Write-Host "=== Running all experiments ($TrainRuns train runs, device=$Device) ===" -ForegroundColor Cyan
    & $Py src/meg_pipeline.py run-all --data $DataDir --out $ResultsDir --train-runs $TrainRuns --device $Device
}

function Run-Postprocess {
    Write-Host "=== Generating summary, bootstrap CIs, and figures ===" -ForegroundColor Cyan
    & $Py src/meg_pipeline.py summary --out $ResultsDir
    & $Py src/analysis_bootstrap.py --results $ResultsDir --out "$ResultsDir/bootstrap.json" --n-boot 1000
    & $Py src/make_figures.py bundle --results $ResultsDir --out "$ResultsDir/bundle.json"
    & $Py src/make_figures.py figures --bundle "$ResultsDir/bundle.json" --out $FiguresDir
}

switch ($Stage) {
    "test"        { Run-Tests }
    "selftest"    { Run-SelfTest }
    "download"    { Run-Download }
    "run-all"     { Run-Experiments }
    "postprocess" { Run-Postprocess }
    "all" {
        Run-Tests
        Run-Download
        Run-Experiments
        Run-Postprocess
    }
}

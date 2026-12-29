# SMART BONE - train on real knee CTs (VSD lower-extremity dataset), end to end.
#
#   powershell -ExecutionPolicy Bypass -File run_real_pipeline.ps1
#
# Steps: labels -> knee crops -> DiffDRR X-rays at 128^3 -> training -> calibration -> test metrics.
# Uses whichever VSD scans are fully downloaded in D:\SmartBoneData\vsd (run download_vsd.py first).
# Each step skips work that is already done, so the script is safe to re-run.

param(
    [string]$Data = "D:\SmartBoneData",
    [int]$Epochs = 100,
    [int]$Batch = 2,
    [int]$Variants = 8
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
function Step($msg) { Write-Host "`n=== $msg ===" -ForegroundColor Cyan }
function Run { & $py @args; if ($LASTEXITCODE -ne 0) { throw "failed: python $args" } }

$imgs = Join-Path $Data "vsd\lower_extremity_ct\imagesTr"
$ctDir = Join-Path $Data "ct"
$cts = Get-ChildItem $imgs -Filter *_0000.nii.gz -ErrorAction SilentlyContinue
if (-not $cts) { throw "no CT scans in $imgs yet - run download_vsd.py first" }

Step "1/6  Linking $($cts.Count) downloaded CT scans"
New-Item -ItemType Directory -Force $ctDir | Out-Null
foreach ($c in $cts) {
    $dst = Join-Path $ctDir $c.Name
    if (-not (Test-Path $dst)) { New-Item -ItemType HardLink -Path $dst -Target $c.FullName | Out-Null }
}

Step "2/6  Splitting label maps into per-bone masks"
Run convert_vsd_labels.py --vsd "$Data\vsd" --out "$Data\seg"

Step "3/6  Cropping one knee per leg (check the pictures in $Data\raw\qc)"
# --no-hu-fill: VSD labels already cover every knee bone; HU fill would add cables / table as "bone"
Run crop_knees.py --ct-dir $ctDir --seg-dir "$Data\seg" --out "$Data\raw" --no-hu-fill
Run exclude_metal.py --raw "$Data\raw" --out "$Data\excluded"     # knee replacements out

Step "4/6  Rendering synthetic X-rays with DiffDRR (128^3, $Variants poses per training knee)"
if (Test-Path "$Data\knee") { Remove-Item -Recurse -Force "$Data\knee" }   # rebuild: the knee list may have grown
Run prepare_data.py --source ct --ct-dir "$Data\raw\ct" --mask-dir "$Data\raw\masks" --size 128 `
    --variants $Variants --drr diffdrr --out "$Data\knee"

Step "5/6  Training ($Epochs epochs, batch $Batch)"
if (Test-Path "runs\knee\last.pt") { Run train.py --data "$Data\knee" --out runs\knee --epochs $Epochs --batch $Batch --resume runs\knee\last.pt }
else { Run train.py --data "$Data\knee" --out runs\knee --epochs $Epochs --batch $Batch }

Step "6/6  Calibrating the CT-recommendation thresholds and testing"
Run evaluate.py --ckpt runs\knee\best.pt --data "$Data\knee" --split val --calibrate --corrupt mixed
Run evaluate.py --ckpt runs\knee\best.pt --data "$Data\knee" --split test
Run evaluate.py --ckpt runs\knee\best.pt --data "$Data\knee" --split test --corrupt mixed

Step "Done"
Write-Host "Start the app with the real-knee model:"
Write-Host "  python server.py --ckpt runs/knee/best.pt --examples $Data\knee\preview"

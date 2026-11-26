param(
    [int]$Count = 256,
    [int]$Width = 128,
    [int]$Height = 128,
    [int]$Device = 0
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
Push-Location $projectRoot
try {
    $inputDir = 'data\input'
    $outputDir = 'data\output'
    $proofDir = 'proof'
    $exe = 'build\batch_sobel.exe'
    New-Item -ItemType Directory -Force -Path $proofDir | Out-Null

    & (Join-Path $projectRoot 'build.ps1')
    if ($LASTEXITCODE -ne 0) {
        throw 'Build step failed.'
    }

    python scripts\generate_dataset.py --output $inputDir --count $Count --width $Width --height $Height 2>&1 |
        Tee-Object -FilePath (Join-Path $proofDir 'run.log')
    if ($LASTEXITCODE -ne 0) {
        throw 'Dataset generation failed.'
    }

    nvidia-smi 2>&1 | Out-File -FilePath (Join-Path $proofDir 'gpu_info.txt') -Encoding utf8
    & $exe --input $inputDir --output $outputDir --device $Device 2>&1 |
        Tee-Object -FilePath (Join-Path $proofDir 'run.log') -Append
    if ($LASTEXITCODE -ne 0) {
        throw 'CUDA batch processing failed.'
    }

    python scripts\verify_results.py --input $inputDir --output $outputDir --proof $proofDir 2>&1 |
        Tee-Object -FilePath (Join-Path $proofDir 'run.log') -Append
    if ($LASTEXITCODE -ne 0) {
        throw 'Verification failed.'
    }
} finally {
    Pop-Location
}

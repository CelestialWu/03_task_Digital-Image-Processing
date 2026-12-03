param([switch]$Install,[switch]$Download,[switch]$Full)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    if ($Install) {
        python -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'venv creation failed' }
        $env:PIP_CACHE_DIR=Join-Path $PSScriptRoot 'work\pip-cache'
        & .\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
        if ($LASTEXITCODE -ne 0) { throw 'CPU torch installation failed' }
        & .\.venv\Scripts\python.exe -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) { throw 'dependencies installation failed' }
    }
    $python=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (!(Test-Path -LiteralPath $python)) { throw 'Run .\run_all.ps1 -Install first.' }
    function Run-Python {
        param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Arguments)
        & $python @Arguments
        if ($LASTEXITCODE -ne 0) { throw ('Failed: python '+($Arguments -join ' ')) }
    }
    $env:USE_TF='0';$env:LOKY_MAX_CPU_COUNT='6'
    if ($Download) { Run-Python @('scripts/download_data.py');Run-Python @('scripts/download_weights.py') }
    Run-Python @('scripts/inspect_dataset.py')
    Run-Python @('-m','pytest','tests','-q')
    foreach($kind in @('dino','resnet')) { Run-Python @('scripts/extract_features.py','--kind',$kind) }
    Run-Python @('scripts/fit_models.py','--method','traditional')
    Run-Python @('scripts/fit_models.py','--method','resnet')
    foreach($seed in @('42','123','2026')) {
        Run-Python @('scripts/fit_models.py','--method','dino','--seed',$seed)
        Run-Python @('scripts/run_experiment.py','--seed',$seed,'--bootstrap',$(if($seed -eq '42'){'1000'}else{'0'}))
    }
    Run-Python @('scripts/evaluate_localization.py')
    if($Full) {
        foreach($k in @('1','5')) { Run-Python @('scripts/fit_models.py','--method','traditional','--kernel',$k) }
        foreach($k in @('4','12')) { Run-Python @('scripts/fit_models.py','--method','dino','--clusters',$k) }
        foreach($n in @('256','1024')) { Run-Python @('scripts/fit_models.py','--method','dino','--bank',$n) }
        Run-Python @('scripts/run_extensions.py')
        Run-Python @('scripts/benchmark.py')
        Run-Python @('scripts/inspect_dataset.py','--include-test-examples')
        Run-Python @('scripts/generate_figures.py')
        Run-Python @('scripts/generate_relation.py')
        Run-Python @('scripts/generate_extra_diagrams.py')
    }
    Write-Output 'Experiments complete. Start the live demo with .venv\Scripts\python.exe scripts\run_demo.py'
} finally { Pop-Location }

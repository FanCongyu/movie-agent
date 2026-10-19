param([ValidateRange(1024, 65535)][int]$Port = 8000)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskPriorPythonPath = $env:PYTHONPATH
$taskPriorHadoopMode = $env:HADOOP_MODE
$taskPriorResults = $env:ITERATION1_RESULTS_DIR
Push-Location -LiteralPath $taskRoot
try {
    if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
        py -3.13 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Cannot create the Python 3.13 virtual environment.' }
    }
    & '.venv/Scripts/python.exe' -m pip install -r backend/requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Backend dependency installation failed.' }
    if (-not (Test-Path -LiteralPath 'frontend/node_modules')) {
        npm --prefix frontend ci
        if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
    }
    npm --prefix frontend run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    & '.venv/Scripts/python.exe' -c "import shutil; shutil.copytree('frontend/dist','backend/static',dirs_exist_ok=True)"
    $env:PYTHONPATH = Join-Path $taskRoot 'backend'
    $env:HADOOP_MODE = 'local'
    $env:ITERATION1_RESULTS_DIR = Join-Path $taskRoot 'final_submission/MovieLens_Iteration1_Final/results'
    Write-Host "http://127.0.0.1:$Port (Iteration 2; Hadoop governance uses local test mode here.)"
    & '.venv/Scripts/python.exe' -m uvicorn app.main:app --host 127.0.0.1 --port $Port
    if ($LASTEXITCODE -ne 0) { throw 'The local API server stopped with an error.' }
} finally {
    $env:PYTHONPATH = $taskPriorPythonPath
    $env:HADOOP_MODE = $taskPriorHadoopMode
    $env:ITERATION1_RESULTS_DIR = $taskPriorResults
    Pop-Location
}

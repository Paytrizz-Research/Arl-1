$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONPATH = "$PSScriptRoot\src"
Write-Host "Menjalankan Arl Chess Studio (Chessformer + Batched GPU MCTS) di http://127.0.0.1:8000 ..." -ForegroundColor Cyan
& "$PSScriptRoot\.venv\Scripts\python.exe" -m uvicorn arl_chess.web.app:app --host 127.0.0.1 --port 8000

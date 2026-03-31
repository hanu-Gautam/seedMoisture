# SeedGuard AI - Startup Script
# Run this script to start both the FastAPI backend and Streamlit frontend

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  SeedGuard AI - Wheat Quality Analyzer" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check if models exist
if (-Not (Test-Path "model/rf_model.joblib")) {
    Write-Host "Model not found! Training now..." -ForegroundColor Yellow
    python train_model.py
    Write-Host ""
}

Write-Host "Starting FastAPI backend on port 8000..." -ForegroundColor Green
Start-Process -NoNewWindow powershell -ArgumentList "-Command", "cd '$PWD'; python api.py"

Start-Sleep -Seconds 2

Write-Host "Starting Streamlit frontend on port 8501..." -ForegroundColor Green
Write-Host ""
Write-Host "Open your browser at: http://localhost:8501" -ForegroundColor Cyan
Write-Host "API docs available at: http://localhost:8000/docs" -ForegroundColor Cyan
Write-Host ""

streamlit run app.py --server.port 8501

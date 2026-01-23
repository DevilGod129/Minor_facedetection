# PowerShell scripts for accuracy improvements

Write-Host "=== Accuracy Improvement Tools ===" -ForegroundColor Cyan
Write-Host ""

Write-Host "Available Tools:" -ForegroundColor Green
Write-Host "1. Data Augmentation Test"
Write-Host "2. Accuracy Testing"
Write-Host "3. Confidence Calibration"
Write-Host "4. Performance Benchmark"
Write-Host "5. Multi-Session Planner"
Write-Host "6. Background Subtraction Demo"
Write-Host ""

$choice = Read-Host "Select tool (1-6)"

$pythonPath = "..\face_env\Scripts\python.exe"

switch ($choice) {
    "1" {
        Write-Host "Running data augmentation test..." -ForegroundColor Yellow
        & $pythonPath -c "from utils.data_augmentation import *; print('Data augmentation ready')"
    }
    "2" {
        Write-Host "Starting accuracy tester..." -ForegroundColor Yellow
        & $pythonPath utils\accuracy_tester.py
    }
    "3" {
        Write-Host "Starting confidence calibrator..." -ForegroundColor Yellow
        & $pythonPath utils\confidence_calibrator.py
    }
    "4" {
        Write-Host "Running performance benchmark..." -ForegroundColor Yellow
        & $pythonPath utils\benchmark.py
    }
    "5" {
        Write-Host "Opening multi-session planner..." -ForegroundColor Yellow
        & $pythonPath utils\multi_session_manager.py
    }
    "6" {
        Write-Host "Background subtraction demo..." -ForegroundColor Yellow
        & $pythonPath -c "from utils.background_subtraction import *; print('Background subtraction ready')"
    }
    default {
        Write-Host "Invalid choice" -ForegroundColor Red
    }
}

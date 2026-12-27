@echo off
chcp 65001 >nul
title OrthoStage (CEPH / OPG)
echo Starting Backend (Port 8000)...
start "OrthoStage Backend" cmd /k "chcp 65001 >nul && cd /d ""%~dp0backend"" && C:\Python313\python.exe main.py"
timeout /t 4 /nobreak >nul
echo Starting Frontend (Port 5173)...
start "OrthoStage Frontend" cmd /k "chcp 65001 >nul && cd /d ""%~dp0frontend"" && npm run dev"
timeout /t 3 /nobreak >nul
start http://localhost:5173

@echo off
rem Double-click to start LectureLens. Leave this window open while you use the app;
rem close it (or press Ctrl+C) to stop.
title LectureLens
cd /d "%~dp0"

rem Keep the Python environment out of OneDrive/Dropbox-synced folders.
if not defined UV_PROJECT_ENVIRONMENT set "UV_PROJECT_ENVIRONMENT=%USERPROFILE%\.venvs\lecturelens"

where uv >nul 2>nul
if errorlevel 1 (
    echo uv is not installed. Open PowerShell and run:  winget install --id astral-sh.uv -e
    echo Then close this window and double-click this file again.
    pause
    exit /b 1
)
where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo FFmpeg is not installed. Open PowerShell and run:  winget install --id Gyan.FFmpeg -e
    echo Then close this window and double-click this file again.
    pause
    exit /b 1
)

echo.
echo  Starting LectureLens...
echo  The very first start installs everything and can take several minutes.
echo  Your browser will open at http://localhost:8501
echo.
uv sync --quiet --inexact
if errorlevel 1 (
    echo Setup failed - see the messages above.
    pause
    exit /b 1
)

rem Open the browser once the server has had a moment to start.
start "" /min cmd /c "timeout /t 6 /nobreak >nul & start http://localhost:8501"
uv run lecturelens ui
pause

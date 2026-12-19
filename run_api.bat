@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\activate.bat (
  echo Run run_demo.bat once first to create the environment.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
echo API docs: http://localhost:8000/docs
uvicorn api:app --port 8000
pause

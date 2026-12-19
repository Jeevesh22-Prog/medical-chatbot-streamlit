@echo off
cd /d "%~dp0"
set PY=python
where py >nul 2>nul && set PY=py -3
if not exist .venv\Scripts\activate.bat (
  echo Creating virtual environment...
  %PY% -m venv .venv
)
if not exist .venv\Scripts\activate.bat (
  echo.
  echo ERROR: Could not create the environment. Install Python 3.10+ from python.org ^(tick "Add to PATH"^).
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
echo Installing dependencies (first run takes a few minutes)...
pip install -q -r requirements.txt
if errorlevel 1 (
  echo.
  echo ERROR: Dependency install failed. See the messages above.
  pause
  exit /b 1
)
if "%GEMINI_API_KEY%"=="" if "%OPENAI_API_KEY%"=="" echo Tip: get a free Gemini key at https://aistudio.google.com/apikey and paste it in the sidebar.
if exist "%USERPROFILE%\.streamlit\credentials.toml" goto skipcred
mkdir "%USERPROFILE%\.streamlit" 2>nul
> "%USERPROFILE%\.streamlit\credentials.toml" echo [general]
>> "%USERPROFILE%\.streamlit\credentials.toml" echo email = ""
:skipcred
echo Starting app at http://localhost:8501 ...
streamlit run app.py --browser.gatherUsageStats false
pause

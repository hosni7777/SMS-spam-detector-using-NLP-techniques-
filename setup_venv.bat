@echo off
REM ============================================================
REM  Creates .venv for the SMS Spam project and installs everything
REM  Run once from the project folder:  setup_venv.bat
REM ============================================================
cd /d "%~dp0"

REM --- find a Python to create the venv with ---
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY if exist "%USERPROFILE%\anaconda3\python.exe" set "PY=%USERPROFILE%\anaconda3\python.exe"
if not defined PY (
    echo [ERROR] Python not found. Install Python or open this from the Anaconda Prompt.
    pause
    exit /b 1
)

echo [1/4] Creating virtual environment .venv ...
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Could not create .venv
    pause
    exit /b 1
)

echo [2/4] Upgrading pip ...
".venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/4] Installing packages (this can take a few minutes) ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Package install failed. Check your internet connection and run again.
    pause
    exit /b 1
)

echo [4/4] Downloading NLTK data ...
".venv\Scripts\python.exe" -c "import nltk; [nltk.download(p, quiet=True) for p in ['stopwords','punkt','punkt_tab','wordnet']]; print('NLTK data ready')"

echo.
echo ============================================================
echo  DONE. Next:
echo   1. In VS Code, open spam_classifier.ipynb and pick the kernel ".venv"
echo   2. Run all cells, including the last joblib.dump cell
echo   3. Start the app:  .venv\Scripts\python.exe -m streamlit run app.py
echo ============================================================
pause

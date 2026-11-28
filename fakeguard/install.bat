@echo off
cd /d "%~dp0"
python --version >nul 2>&1 || (echo Python 3.10+ is required. Install from python.org and tick "Add to PATH". & exit /b 1)
python -c "import sys; sys.exit(0 if (3,10)<=sys.version_info[:2]<=(3,12) else 1)"
if errorlevel 1 echo WARNING: Python 3.10-3.12 is recommended; PyTorch CPU wheels may be missing for other versions.
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
echo Installing CPU-only PyTorch...
pip install torch --index-url https://download.pytorch.org/whl/cpu || exit /b 1
pip install -r requirements.txt || exit /b 1
python scripts\init_env.py
echo.
echo Downloading AI models (about 1-2 GB, one time)...
python scripts\download_models.py
echo.
echo Install complete. Next: setup_ganache.bat (once), start_ganache.bat, deploy_contract.bat, run.bat

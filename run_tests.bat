@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m unittest discover -s tests -t . -v
REM Real model tests:  set RUN_MODEL_TESTS=1  before running (downloads models)

@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python scripts\compile_and_deploy.py

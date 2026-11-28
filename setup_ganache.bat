@echo off
where node >nul 2>&1 || (echo Node.js is required. Install the LTS version from nodejs.org & exit /b 1)
npm install -g ganache

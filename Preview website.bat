@echo off
cd /d "%~dp0"
echo Starting website preview... (close this window to stop it)
where quarto >nul 2>nul
if %errorlevel%==0 (set Q=quarto) else (set Q="C:\Program Files\Quarto\bin\quarto.exe")
%Q% preview --port 4200
pause
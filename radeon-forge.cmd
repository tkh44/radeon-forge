@echo off
setlocal
"%~dp0build\radeon-forge.exe" %*
exit /b %errorlevel%

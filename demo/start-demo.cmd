@echo off
setlocal
pushd "%~dp0.." || exit /b 1

set "SAFEPOOL_DEMO_PYTHON=python"
if exist "D:\Miniconda\envs\course\python.exe" set "SAFEPOOL_DEMO_PYTHON=D:\Miniconda\envs\course\python.exe"

if exist "runs\gate5-deps\" (
    "%SAFEPOOL_DEMO_PYTHON%" -X utf8 -m demo --deps-dir "runs\gate5-deps" %*
) else (
    "%SAFEPOOL_DEMO_PYTHON%" -X utf8 -m demo %*
)
set "SAFEPOOL_DEMO_EXIT=%ERRORLEVEL%"
popd

if not "%SAFEPOOL_DEMO_EXIT%"=="0" if "%~1"=="" pause
exit /b %SAFEPOOL_DEMO_EXIT%

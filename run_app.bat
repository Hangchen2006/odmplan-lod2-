@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
title odmplan - ODM-style UAV image modeling

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

rem ======================================================================
rem 1) Pick a Python that can actually run the GUI.
rem    Every candidate is probed with PyQt5 + PyOpenGL + OpenCV + NumPy + Pillow,
rem    the first one that passes is used. Moving the project to another machine
rem    no longer requires hand-editing this file.
rem ======================================================================
set "PYTHON="
call :try "D:\anaconda\envs\pytorch\python.exe"
call :try "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
call :try "%ProgramFiles%\Python312\python.exe"
call :try "C:\anaconda3\python.exe"
call :try "%USERPROFILE%\anaconda3\python.exe"
call :try "%USERPROFILE%\miniconda3\python.exe"
call :try "%ProgramData%\anaconda3\python.exe"
if not defined PYTHON call :try_py_launcher

if not defined PYTHON (
  echo [ERROR] No usable Python 3.12 found.
  echo         Required modules: PyQt5, PyOpenGL, opencv-python, numpy, Pillow.
  echo.
  echo   Install them with:
  echo       py -3.12 -m pip install -r requirements.txt
  echo   or add your python.exe path as the first "call :try" line above.
  echo.
  pause
  exit /b 1
)

rem ======================================================================
rem 2) Optional shared recon site-packages (pycolmap / open3d / tifffile / reportlab)
rem ======================================================================
set "RECON_SITE="
if exist "D:\anaconda\envs\recon\Lib\site-packages\pycolmap" set "RECON_SITE=D:\anaconda\envs\recon\Lib\site-packages"

set "PYTHONPATH=%ROOT%"
if exist "%ROOT%\vendor" set "PYTHONPATH=%PYTHONPATH%;%ROOT%\vendor"
if exist "%ROOT%\..\test\vendor" set "PYTHONPATH=%PYTHONPATH%;%ROOT%\..\test\vendor"
if defined RECON_SITE set "PYTHONPATH=%PYTHONPATH%;%RECON_SITE%"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%ROOT%"
if errorlevel 1 (
  echo [ERROR] cannot enter %ROOT%
  pause
  exit /b 1
)

rem ======================================================================
rem 3) Missing reconstruction deps only warn - the viewer still opens
rem ======================================================================
"%PYTHON%" -c "import pycolmap, open3d, tifffile, reportlab" >nul 2>&1
if errorlevel 1 (
  echo [WARN] Missing reconstruction modules: pycolmap / open3d / tifffile / reportlab.
  echo        The window will open, but "Start reconstruction" will fail.
  echo        Fix: "%PYTHON%" -m pip install -r requirements.txt
  echo.
)

echo [INFO] Python: %PYTHON%
"%PYTHON%" "%ROOT%\app.py" %*
if errorlevel 1 (
  echo.
  echo The application exited with an error. See the log above.
  pause
)
exit /b 0

:try
rem %1 = candidate python.exe; accept it only if the GUI imports succeed.
if defined PYTHON goto :eof
if not exist "%~1" goto :eof
"%~1" -c "import PyQt5, OpenGL, cv2, numpy, PIL" >nul 2>&1
if errorlevel 1 goto :eof
set "PYTHON=%~1"
goto :eof

:try_py_launcher
if defined PYTHON goto :eof
where py >nul 2>&1
if errorlevel 1 goto :eof
for /f "usebackq delims=" %%E in (`py -3.12 -c "import sys; print(sys.executable)" 2^>nul`) do set "PY_TRY=%%E"
if not defined PY_TRY goto :eof
call :try "!PY_TRY!"
goto :eof

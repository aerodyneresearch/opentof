@echo off
rem ============================================================================
rem Double-click this file to open the OpenTof start panel.
rem
rem The first time, it creates a virtual environment (a private set of Python
rem packages) in the folder .venv_panel next to this file and installs OpenTof in
rem it. That needs an internet connection and takes a few minutes. After that, the
rem panel opens right away.
rem
rem To start over, delete the folder .venv_panel. Nothing else is changed.
rem ============================================================================
setlocal
title OpenTof-NRT
set "ROOT=%~dp0"
set "ENV=%ROOT%.venv_panel"
set "ENVPY=%ENV%\Scripts\python.exe"

rem Settings of other Python programs on this computer must not interfere
set "PYTHONPATH="
set "PYTHONHOME="
rem Only look for Python versions that are there, don't let "py" download others
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"

if not exist "%ROOT%examples\start_panel.py" goto not_extracted

rem --- Is everything installed already? ----------------------------------------
rem After a successful installation, two small files are left in the environment:
rem the folder it was made for, and a copy of pyproject.toml, which lists the
rem packages that OpenTof needs. If the folder was moved or the list has changed
rem with a new version of OpenTof, the installation is repeated.
if not exist "%ENVPY%" goto install
"%ENVPY%" -c "" >nul 2>&1
if errorlevel 1 goto install
if not exist "%ENV%\installed_for.txt" goto install
set "OLDROOT="
set /p OLDROOT=<"%ENV%\installed_for.txt"
if not [%OLDROOT%]==["%ROOT%"] goto install
fc /b "%ROOT%pyproject.toml" "%ENV%\installed_pyproject.toml" >nul 2>&1
if errorlevel 1 goto install

:start
rem pythonw.exe is Python without a console, so this window can close
start "" "%ENV%\Scripts\pythonw.exe" "%ROOT%examples\start_panel.py"
exit /b 0

rem --- Installation ------------------------------------------------------------
:install
echo.
echo  OpenTof needs to be set up. This happens only the first time, and after
echo  some updates. It takes a few minutes and needs an internet connection.
echo.
echo  Please leave this window open. The start panel opens when it is done.
echo.
call :find_python
if defined PY goto create

echo  Python 3.12 or newer was not found on this computer.
echo.
where winget >nul 2>&1
if errorlevel 1 goto no_python
set "ANSWER="
set /p "ANSWER= Download and install Python 3.14 from python.org now? [Y/N] "
if /i not "%ANSWER%"=="Y" goto no_python
winget install --id Python.Python.3.14 --exact --source winget --scope user
call :find_python
if not defined PY goto no_python

:create
echo  Creating the virtual environment...
rem --clear removes what may be left from an earlier, incomplete installation
%PY% -m venv --clear "%ENV%"
if errorlevel 1 goto failed
rem Keeps the environment out of git
>"%ENV%\.gitignore" echo *

echo  Installing OpenTof and the packages it needs...
echo.
"%ENVPY%" -m pip install --disable-pip-version-check --prefer-binary -e "%ROOT%."
if errorlevel 1 goto failed

copy /y "%ROOT%pyproject.toml" "%ENV%\installed_pyproject.toml" >nul
>"%ENV%\installed_for.txt" echo "%ROOT%"
echo.
echo  Done. Opening the start panel...
goto start

rem --- Problems ----------------------------------------------------------------
:not_extracted
echo.
echo  The other OpenTof files were not found next to this file.
echo  If you downloaded a .zip file, right-click it, choose "Extract All...", and
echo  then double-click "Start OpenTof-NRT.bat" in the extracted folder.
goto stop

:no_python
echo.
echo  Please install Python 3.12 or newer from https://www.python.org/downloads/
echo  and then double-click "Start OpenTof-NRT.bat" again.
goto stop

:failed
echo.
echo  The installation did not work. The reason should be in the messages above.
echo  Often it is a missing internet connection. To try again, double-click
echo  "Start OpenTof-NRT.bat" again.
goto stop

:stop
echo.
pause
exit /b 1

rem --- Finding Python ----------------------------------------------------------
rem Sets PY to the command of the first suitable Python. The versions that OpenTof
rem was used with come first, because packages may not be ready for a brand new one.
:find_python
set "PY="
call :try py -3.14
call :try py -3.13
call :try py -3.12
call :try python
call :try py -3
rem Right after an installation, Windows does not know the new Python by name yet
call :try "%LOCALAPPDATA%\Programs\Python\Python314\python.exe"
exit /b 0

:try
if defined PY exit /b 0
%* -c "import sys, tkinter, venv; sys.exit(not (sys.version_info >= (3, 12) and sys.maxsize > 2**32))" >nul 2>&1
if not errorlevel 1 set PY=%*
exit /b 0

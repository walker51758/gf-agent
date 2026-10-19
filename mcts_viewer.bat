@echo off
setlocal enabledelayedexpansion
title gf-agent MCTS

rem --- paths -------------------------------------------------------------
rem   PY must be the project virtual environment.  The system Python 3.13 has no
rem   shellingham and dies on import before any of this code is reached.
set "PY=D:\python_envs\gf_agent\Scripts\python.exe"
set "REPO=D:\BigFiles\gf-agent"

rem   A cache that already exists on disk, so the run never needs rqdatac.
rem   round_2223_expanded carries the fundamental panels (balance, cashflow,
rem   income) as well as price/volume, which the registry-only runs cannot use.
set "CACHE=%REPO%\git_ignore_folder\gf_quant\search_test\round_2223_expanded\cache"
set "PORT=8848"
rem ------------------------------------------------------------------------

if not exist "%PY%" (
  echo.
  echo  [X] Interpreter not found: %PY%
  echo      Point PY at D:\python_envs\gf_agent, never the system Python.
  echo.
  pause
  exit /b 1
)

cd /d "%REPO%" || exit /b 1

echo.
echo  ===============================================================
echo    gf-agent    MCTS search  +  tree viewer
echo  ===============================================================
echo.
echo    [1] Viewer only
echo    [2] Viewer + new search     full   (LLM proposal rounds, 72 credits)
echo    [3] Viewer + new search     smoke  (20 credits, chain check only)
echo    [Q] Quit
echo.
choice /c 123Q /n /m " Choose: "

if errorlevel 4 goto :quit
if errorlevel 3 goto :fast
if errorlevel 2 goto :full
goto :viewer_only

rem ---------------------------------------------------------------------
rem   Credits: 72 is the plan's default and formal-run setting; 20 is the
rem   smoke run, which only checks that the chain works end to end.
set "CREDITS=72"
set "SMOKE_CREDITS=20"
rem ---------------------------------------------------------------------
:full
call :start_viewer
call :start_search "" %CREDITS%
goto :end

:fast
call :start_viewer
call :start_search "--no-proposals" %SMOKE_CREDITS%
goto :end

:viewer_only
call :start_viewer
goto :end

:quit
exit /b 0
rem ---------------------------------------------------------------------


:start_viewer
echo.
echo  Starting viewer on http://127.0.0.1:%PORT% ...
rem   %PY% carries no spaces, so it is deliberately left unquoted: `start` treats
rem   a quoted first token as the window title, and a quoted program path as the
rem   title too when the title is already set, which silently starts nothing.
start "MCTS Viewer" /D "%REPO%" %PY% -m rdagent.app.gf_rd_loop.viewer --port %PORT%
call :wait_port %PORT%
if errorlevel 1 (
  echo  [!] Nothing is listening on %PORT% yet.  Check the viewer window.
) else (
  start "" "http://127.0.0.1:%PORT%/"
)
exit /b 0


:start_search
echo.
set "RUNNAME=viewer_run"
set /p "RUNNAME=Run name  [Enter = %RUNNAME%]: "
if "%RUNNAME%"=="" set "RUNNAME=viewer_run"
set "RUNCREDITS=%~2"
if "%RUNCREDITS%"=="" set "RUNCREDITS=%CREDITS%"
echo.
echo  Starting a new tree  ->  %RUNNAME%   (%RUNCREDITS% credits)
echo  cache   %CACHE%
echo  window  2020-01-01 .. 2024-12-31 (the effective window is printed after the run)
echo  journal on, so the page can replay the run afterwards
echo.
"%PY%" -m rdagent.app.gf_rd_loop.search --data-root test --run-name "%RUNNAME%" --fresh-tree --credits %RUNCREDITS% --eval-start 2020-01-01 --eval-end 2024-12-31 --cache-root "%CACHE%" --no-pull %~1
echo.
echo  Search finished.  Pick %RUNNAME% in the page to replay it.
exit /b 0


:wait_port
set /a _tries=0
:wait_port_loop
netstat -an | find "LISTENING" | find ":%~1" >nul && exit /b 0
set /a _tries+=1
if %_tries% gtr 25 exit /b 1
ping -n 2 127.0.0.1 >nul
goto :wait_port_loop


:end
echo.
pause
exit /b 0

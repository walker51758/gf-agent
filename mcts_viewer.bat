@echo off
setlocal enabledelayedexpansion
title gf-agent MCTS

rem --- paths -------------------------------------------------------------
rem   PY must be the project virtual environment.  The system Python 3.13 has no
rem   shellingham and dies on import before any of this code is reached.
set "PY=D:\python_envs\gf_agent\Scripts\python.exe"
set "REPO=D:\BigFiles\gf-agent"

rem   The cache the search reads.  This is the full-index cache: every name
rem   that was a member of 000985.XSHG on at least one day of the window, so
rem   the cross-section is the whole universe and not a sample of it.  It
rem   holds the fundamental panels (balance, cashflow, income) as well as
rem   price/volume, and the registry-only runs can use those.
set "CACHE=%REPO%\git_ignore_folder\gf_quant\search_cache_csi_all_share_2020_2024"
set "PORT=8848"
rem -------------------------------------------------------------------------

if not exist "%PY%" (
  echo.
  echo  [X] Interpreter not found: %PY%
  echo      Point PY at D:\python_envs\gf_agent, never the system Python.
  echo.
  pause
  exit /b 1
)

if not exist "%CACHE%\manifest.json" (
  echo.
  echo  [X] No cache at %CACHE%
  echo      Build it with scripts\build_csi_all_share_cache.py, or point CACHE
  echo      at a cache that is already on disk.
  echo.
  pause
  exit /b 1
)

rem   The window the run asks for is the cache's own first and last trading
rem   day, read from its manifest.  Asking for a wider window than the cache
rem   holds makes every run report a truncated effective window, which reads
rem   as a data problem when it is only the request that was wide.
set "EVALSTART="
set "EVALEND="
for /f "usebackq tokens=1,2" %%a in (`%PY% -c "import json,sys;m=json.load(open(sys.argv[1]));print(m['start'],m['end'])" %CACHE%\manifest.json`) do (
  set "EVALSTART=%%a"
  set "EVALEND=%%b"
)
if not defined EVALSTART (
  echo.
  echo  [X] The cache manifest at %CACHE% did not name a window.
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
echo    cache   %CACHE%
echo    window  %EVALSTART% .. %EVALEND%   (the cache's own trading days)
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
echo  window  %EVALSTART% .. %EVALEND%   (the cache's own trading days)
echo  journal on, so the page can replay the run afterwards
echo.
"%PY%" -m rdagent.app.gf_rd_loop.search --data-root test --run-name "%RUNNAME%" --fresh-tree --credits %RUNCREDITS% --eval-start %EVALSTART% --eval-end %EVALEND% --cache-root "%CACHE%" %~1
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

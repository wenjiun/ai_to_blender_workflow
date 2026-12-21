@echo off
setlocal
cd /d "%~dp0"

if "%~1"=="" (
  echo Usage: run_bot.bat ^<bot_folder_name^> [extra pipeline.py flags]
  echo Example: run_bot.bat explorer_bot
  echo Example: run_bot.bat explorer_bot --skip-render
  pause
  exit /b 1
)

set "BOT_NAME=%~1"
shift
set "EXTRA_ARGS="
:collect
if "%~1"=="" goto run
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto collect

:run
if not exist "bots\%BOT_NAME%\spec.json" (
  echo [ERROR] Could not find bots\%BOT_NAME%\spec.json
  pause
  exit /b 1
)

blender --background --factory-startup --python-exit-code 1 --python core\pipeline.py -- --bot "%BOT_NAME%" --render-refs %EXTRA_ARGS%
if errorlevel 1 (
  echo.
  echo [ERROR] Pipeline failed for "%BOT_NAME%". See traceback above.
) else (
  echo.
  echo [DONE] Finished "%BOT_NAME%".
)
pause
@echo off
chcp 65001 >nul
setlocal EnableExtensions
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0.venv\Scripts\python.exe"

echo ============================================
echo   MSIFT smoke test
echo ============================================
echo.

if not exist "%PY%" (
    echo [ERROR] venv not found: %PY%
    echo Run the setup steps in README.md first.
    call :maybe_pause
    exit /b 1
)

echo [1/4] Checking environment...
"%PY%" check_env.py
if errorlevel 1 (
    echo.
    echo [ERROR] environment check failed, see above.
    call :maybe_pause
    exit /b 1
)
echo.

echo [2/4] Generating synthetic dataset -^> data\smoke
"%PY%" make_dataset.py --mode synthetic --dst "data\smoke" --classes 4 --n-train 20 --n-test 10 --ratio 1.0 --gen-per-class 30
if errorlevel 1 goto fail
echo.

echo [3/4] Training 5 epochs -^> runs\smoke
"%PY%" train.py --data "data\smoke" --out "runs\smoke" --epochs 5 --num-classes 4
if errorlevel 1 goto fail
echo.

echo [4/4] Evaluating best checkpoint
"%PY%" evaluate.py --ckpt "runs\smoke\seed0\best.pt" --data "data\smoke" --num-classes 4
if errorlevel 1 goto fail
echo.

echo ============================================
echo   Done. Accuracy here means nothing about
echo   the paper - it only proves the pipeline works.
echo   Output: runs\smoke\seed0\  (best.pt / history.json / eval.json)
echo ============================================
call :maybe_pause
exit /b 0

:fail
echo.
echo [FAILED] see the error above.
call :maybe_pause
exit /b 1

:maybe_pause
if not "%MSIFT_NO_PAUSE%"=="" exit /b 0
pause
exit /b 0

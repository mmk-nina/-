@echo off
chcp 936 >nul
echo ============================================================
echo   MSIFT - run all result scripts
echo ============================================================
echo.
echo [1/2] paper_results.py ...
python "D:\工程训练\assiagnment\MSIFT-repro\paper_results.py"
if errorlevel 1 goto :fail
echo.
echo [2/2] show_results.py ...
python "D:\工程训练\assiagnment\MSIFT-repro\show_results.py"
if errorlevel 1 goto :fail
echo.
echo ============================================================
echo   ALL DONE
echo ============================================================
pause
exit /b 0
:fail
echo [ERROR] script failed
pause
exit /b 1

@echo off
title FairFace USB Webcam Real-time Demographic Analyzer
echo ================================================================
echo    Starting FairFace Real-time Webcam Demographic Analyzer
echo    Environment: Conda (fairface)
echo ================================================================
call "%USERPROFILE%\miniconda3\condabin\conda.bat" activate fairface 2>nul || call conda activate fairface 2>nul
python fairface_realtime.py --camera 0
pause

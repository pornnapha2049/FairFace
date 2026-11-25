@echo off
title FairFace Demographic Analysis (Snapshot)
echo ================================================================
echo    Capturing from Webcam and Analyzing with FairFace
echo    Environment: Conda (fairface)
echo ================================================================
call "%USERPROFILE%\miniconda3\condabin\conda.bat" activate fairface 2>nul || call conda activate fairface 2>nul
python capture_analysis.py --camera 0 --wait-for-face --timeout 15
pause

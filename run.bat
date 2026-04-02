@echo off
REM ====================================================
REM Conformal Normalization RNN Training Script (Windows)
REM ====================================================

echo [1/3] Setting up Python virtual environment...
python -m venv .venv
call .venv\Scripts\activate.bat

echo [2/3] Installing dependencies...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo [3/3] Initiating Model Training (Nonlinear GELU, device auto)...
python train.py --model-type nonlinear --activation gelu --device auto --run-name run_nonlinear_gelu

echo Training completed! Logs and models saved to .\outputs\
pause

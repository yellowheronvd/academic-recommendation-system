@echo off
:loop
echo Starting app.py...
conda activate CAR
python app.py
echo app.py crashed. Restarting in 3 seconds...
timeout /t 3
goto loop

@echo off
:loop
echo Starting web_app.py...
conda activate CAR
python web_app.py
echo web_app.py crashed. Restarting in 3 seconds...
timeout /t 3
goto loop

@echo off
rem Start Sensor Coverage Studio inside WSL (Ubuntu-22.04) without leaving a console window open.
rem The GUI window is shown by WSLg; program output goes to logs\ in the project folder.
rem If nothing appears, run this in a terminal window to see the error messages:
rem     wsl.exe -d Ubuntu-22.04 -- bash /home/czj/sensor-coverage-studio/run.sh
rem Note: Start-Process joins the arguments with spaces and does not quote them, so none may contain a space.
powershell -NoProfile -WindowStyle Hidden -Command "Start-Process -FilePath wsl.exe -ArgumentList '-d','Ubuntu-22.04','--','bash','/home/czj/sensor-coverage-studio/run.sh' -WindowStyle Hidden"

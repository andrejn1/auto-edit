@echo off
REM Gera o .exe localmente (precisa de Python SO para construir; quem usar o app nao precisa)
python -m pip install numpy pyinstaller || goto :err
python -m PyInstaller --onefile --windowed --name HighlightEditor highlight_editor.py || goto :err
powershell -NoProfile -Command "Invoke-WebRequest 'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip' -OutFile ff.zip; Expand-Archive ff.zip -DestinationPath ff -Force; New-Item -ItemType Directory -Force FiveM-Highlight-Editor | Out-Null; Copy-Item dist\HighlightEditor.exe FiveM-Highlight-Editor\; Copy-Item (Get-ChildItem ff -Recurse -Filter ffmpeg.exe | Select -First 1).FullName FiveM-Highlight-Editor\; Copy-Item (Get-ChildItem ff -Recurse -Filter ffprobe.exe | Select -First 1).FullName FiveM-Highlight-Editor\" || goto :err
echo.
echo PRONTO! Use a pasta FiveM-Highlight-Editor (HighlightEditor.exe + ffmpeg + ffprobe).
pause & exit /b
:err
echo ERRO no build.
pause

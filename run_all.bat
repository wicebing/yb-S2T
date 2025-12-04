@echo off
REM Enhanced run_all.bat to automate dependency installation and CUDA checks

setlocal

REM Default paths - change if needed
set "INPUT_DIR=C:\Users\icebi\Downloads\propAudio"
set "OUTPUT_DIR=C:\Users\icebi\Downloads\propText"
set "PARALLEL=1"

REM Create virtual environment if not exists
echo === Checking virtual environment ===
if not exist "venv\Scripts\activate.bat" (
  echo Virtual environment not found. Creating one...
  python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install required Python packages
echo Installing required Python packages...
pip install --upgrade pip
pip install faster-whisper torch onnxruntime-gpu imageio-ffmpeg requests google-generativeai

REM Verify CUDA availability
echo Verifying CUDA availability...
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"

REM Verify ffmpeg availability
echo Verifying ffmpeg availability...
where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo ffmpeg not found in PATH. Installing imageio-ffmpeg as fallback.
  pip install imageio-ffmpeg
) else (
  echo ffmpeg found.
)

REM Run batch transcription
echo Running batch transcription...
for %%F in ("%INPUT_DIR%\*.mp3" "%INPUT_DIR%\*.wav" "%INPUT_DIR%\*.m4a" "%INPUT_DIR%\*.flac" "%INPUT_DIR%\*.mp4") do (
  if exist "%%~fF" (
    echo Processing: %%~nF
    python transcribe_and_refine.py "%%~fF" -o "%OUTPUT_DIR%" --chunk-minutes 10 --parallel-workers 1 --no-refine
  )
)

echo Batch transcription completed.
endlocal
pause

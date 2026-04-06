@echo off
echo ============================================
echo CP-Detect AI Project Setup
echo ============================================

REM Step 1: Install dependencies
echo Installing dependencies...
pip install -r requirements.txt

REM Step 2: Set Python path
set PYTHONPATH=%PYTHONPATH%;%CD%

REM Step 3: Train model
echo.
echo Training LSTM model...
python -c "import sys; sys.path.append(r'%CD%'); from models.train_lstm import main; main()"

REM Step 4: Evaluate model
echo.
echo Evaluating model...
python -c "import sys; sys.path.append(r'%CD%'); from models.evaluate_model import main; main()"

REM Step 5: Run app
echo.
echo Starting Flask application...
echo Open browser and go to: http://localhost:5000
python -c "import sys; sys.path.append(r'%CD%'); from app import app; app.run(debug=True, port=5000)"

pause
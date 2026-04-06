"""
CP-Detect AI – Entry point
Run: python run.py
Then open: http://localhost:5000
Demo login: doctor@cpdetect.ai / doctor123
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from app import app

if __name__ == '__main__':
    os.makedirs('static/uploads', exist_ok=True)
    os.makedirs('static/pose', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    print("="*60)
    print("  CP-Detect AI  — Early Prediction of Infant Cerebral Palsy")
    print("="*60)
    print("  URL      : http://localhost:5000")
    print("  Login    : doctor@cpdetect.ai  /  doctor123")
    print("  Alt login: admin@cpdetect.ai   /  admin123")
    print("="*60)
    app.run(debug=True, port=5000, host='0.0.0.0')

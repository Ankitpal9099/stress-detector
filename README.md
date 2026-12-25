# Stress Level Detector: Frontend + Backend

Detects stress from wearable signals (heart rate, HRV, skin conductance, temperature, movement) and explains why.

```
stress-fullstack/
  backend/    FastAPI + scikit-learn/XGBoost + SHAP (+ optional PyTorch CNN and Grad-CAM)
  frontend/   plain HTML/CSS/JS website that calls the backend
```

The two halves only meet through the API, so they can be hosted separately.

## Quick start (two terminals)

Keep the folder at a short path such as `C:\projects\stress-fullstack`.

Terminal 1, backend:
```powershell
cd backend
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.train
uvicorn api:app --reload
```

Terminal 2, frontend:
```powershell
cd frontend
py -m http.server 5173
```

Open http://localhost:5173 (API docs: http://localhost:8000/docs).

Details: `backend/README.md` and `frontend/README.md`.

## Tests

```powershell
cd backend
python -m pytest -q        # API and model tests (needs `python -m src.train` first)
cd ..
node --test tests/         # heart maths of the Heart band tab, including My calm (Node 18 or newer)
```

## Demo data

The model trains on synthetic data until you add the real WESAD dataset (see the backend README), so predictions and scores are illustrative. This is a learning project, not a medical device.

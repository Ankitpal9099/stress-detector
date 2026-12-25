# Stress Level Detector: Backend (FastAPI)

The ML half of the project: data, models, SHAP, the optional PyTorch raw-signal model and Grad-CAM, served as a JSON/PNG API. The website in `../frontend` talks to this API.

> **Demo data warning.** Out of the box the model trains on synthetic data, so the accuracy numbers say nothing about real people. To use real signals, get the WESAD dataset and run `python -m src.wesad_loader --wesad-dir <path>` (add `--raw` for the deep model), then train again.

## Run it

Keep this folder at a short path (for example `C:\projects\stress-fullstack`). A very long path makes PyTorch and matplotlib fail on Windows with "DLL load failed".

```powershell
cd backend
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.train          # makes data/, models/ and the comparison table (about 1-2 minutes)
python -m src.explain        # makes reports/shap_summary.png
uvicorn api:app --reload     # API on http://localhost:8000, docs on http://localhost:8000/docs
```

Optional, for the raw-signal model and Grad-CAM:

```powershell
pip install -r requirements-deep.txt
python -m src.train_deep     # 1D-CNN; add --arch cnn_lstm for the CNN-LSTM
```
Restart `uvicorn` afterwards. `/meta` then reports `deep.available = true`, and `/gradcam` plus the second replay line start working.

## Endpoints

| Method | Path | What it returns |
|---|---|---|
| GET | `/health` | `{"status": "ok", "model_loaded": true}` |
| GET | `/meta` | classes, the 11 features with slider ranges, typical windows per class, model scores, and the heart-only model's score (`heart`) |
| POST | `/predict` | `{"features": {...}}` gives class probabilities and the stress probability |
| POST | `/predict_heart` | `{"features": {"hr_mean", "hr_std", "rmssd", "sdnn"}}` gives the same answer from heart rate and HRV only, for a Bluetooth heart-rate band (501 if that model was not trained) |
| POST | `/explain` | same body, returns a PNG SHAP waterfall (optional `class_name`) |
| GET | `/subjects` | recorded subjects |
| GET | `/replay/{subject}` | stress probability per window, plus the deep model curve if available |
| GET | `/gradcam?subject=S03&t=25` | PNG Grad-CAM of one window (501 without the deep model) |
| GET | `/results` | cross-validation scores of every model |
| GET | `/reports/{name}` | saved plots: `confusion_matrix.png`, `confusion_matrix_deep.png`, `shap_summary.png`, `gradcam_examples.png` |

`reports/` ships with plots and result tables from a run that included the PyTorch models. So `/results` and `/reports/*` still show the deep-model rows and images on a server that has no PyTorch; only `/gradcam` and the second replay line need the live deep model.

Example:

```powershell
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"features\": {\"hr_mean\": 95, \"hr_std\": 6, \"rmssd\": 25, \"sdnn\": 40, \"eda_mean\": 6, \"eda_std\": 0.8, \"eda_peaks\": 9, \"eda_slope\": 0.02, \"temp_mean\": 33, \"temp_slope\": -0.01, \"movement\": 0.2}}"
```

## Settings

- `CORS_ORIGINS`: comma-separated addresses allowed to call the API. Default `*` (any site). When you deploy, set it to your frontend's address.

## Tests

```powershell
python -m pytest -q          # needs `python -m src.train` first; deep tests skip without PyTorch
```

## Deploy (Render)

`render.yaml` builds the API on Render's free plan: it installs the requirements, trains the demo model and starts `uvicorn`. PyTorch is left out to fit in 512 MB of memory, so `/gradcam` answers 501 there. The free plan sleeps when idle, so the first request after a pause is slow.

## Layout

```
api.py                 the FastAPI app (all endpoints)
src/                   config, synthetic data, WESAD loader, training, SHAP, deep model, Grad-CAM
tests/                 pipeline, deep model, Grad-CAM and API tests
reports/               plots made by training
render.yaml            Render Blueprint
```

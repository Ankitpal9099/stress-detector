# Stress Level Detector: Frontend (plain HTML/CSS/JS)

A static website with three tabs: **Live check** (sliders, prediction, SHAP explanation), **Session replay** (chart you can play, plus Grad-CAM when the backend has the deep model) and **Model and data** (scores and plots). It has no build step and no dependencies. All the ML runs in the backend.

## Run it

1. Start the backend first (see `../backend/README.md`), so `http://localhost:8000` answers.
2. Serve this folder with any static server, for example:

```powershell
cd frontend
py -m http.server 5173
```
3. Open http://localhost:5173

Opening `index.html` by double-click also works in most browsers, because the backend allows cross-site requests.

## Point it at your backend

Edit `config.js`:

```js
window.API_URL = "https://stress-detector-api.onrender.com";
```

Then the same folder can go to any static host (Netlify, Vercel, GitHub Pages, Render Static Site). Set the backend's `CORS_ORIGINS` to that site's address.

## Files

```
index.html   page structure
style.css    look
app.js       talks to the API, draws the replay chart
config.js    the one setting: where the API lives
```

If the page shows "Cannot reach the API", the backend is not running or `API_URL` is wrong.

# Stress Level Detector: Frontend (plain HTML/CSS/JS)

A static website with four tabs. It has no build step and no dependencies. All the ML runs in the backend.

- **Live check**: 11 sliders grouped by signal. Drag a slider, or click its number and type an exact value. Small dots show where a typical Low, Medium and High window sits, the closest one to your value is ringed, and a line says how many signals are closest to which state (a plain description of the sliders, not the model's answer). Pick a typical window or a random one, and the page shows a stress meter (Low at the left end, High at the right end, one position blended from the three class probabilities), the three class probabilities, a short piece of advice, a SHAP picture of why, and a small chart of your recent checks. "Copy link to this window" puts the 11 values in the address, so anyone who opens it sees the same window.
- **Heart band**: live heart rate from a Bluetooth heart-rate band (Web Bluetooth, standard Heart Rate service), or a simulated band for demos and for browsers without Bluetooth. The page keeps the last 60 seconds of beats, works out four numbers (mean heart rate, heart-rate spread, RMSSD, SDNN, defined exactly as in `backend/src/wesad_loader.py`) and asks `POST /predict_heart` for a reading every 5 seconds, after the first 30 seconds of data. It shows the live heart rate, a 3-minute chart, a stress meter with a short smoothing step, and the meter over time. It reconnects by itself if the band drops, says plainly when a band sends no beat intervals (then HRV and the reading are impossible), when the band is off the skin, or when the data goes quiet, and keeps the screen awake while measuring. Only the four summary numbers leave the page; heartbeats are not stored. Needs Chrome or Edge (Windows, Mac, Linux, Android) on https or localhost; Safari, Firefox and iPhones have no Web Bluetooth.
- **Session replay**: play a recorded session window by window on a chart (0.5x to 4x), hover or click to inspect any window, and see how often the model agrees with the recorded label. When the backend has the deep model it also shows the raw-signal model line and a Grad-CAM picture.
- **Model and data**: best model, all scores with small bars, a plain-language glossary and the report pictures (click one to enlarge it).

Other things it does:

- Light and dark theme (follows the system, and the toggle remembers your choice).
- A "waking up the server" screen. On a free host the backend sleeps when idle, so the first visit can take up to a minute. The page retries by itself and opens when the server answers.
- Works with a keyboard and a screen reader (labelled sliders, tab arrows, live announcements of the result). Respects "reduce motion". Layout works from phone width up.
- Strict Content-Security-Policy: no inline scripts or styles, all server text is inserted as plain text.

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

Then the same folder can go to any static host (Netlify, Vercel, GitHub Pages, Render Static Site). Set the backend's `CORS_ORIGINS` to that site's address. The page's Content-Security-Policy allows `https:` API addresses and `localhost`; if you host the API on plain `http` somewhere else, add it to `connect-src` in `index.html`.

## Files

```
index.html   page structure, Content-Security-Policy and link-preview tags
style.css    look (light and dark colours are variables at the top)
theme.js     sets the theme before the page paints, so there is no flash
app.js       talks to the API, draws the gauge, ECG, charts and replay
hrv.js       heart maths with no page code: Bluetooth packet parser, beat cleaning, the 4 features, a simulated band
band.js      the Heart band tab: Bluetooth, simulator, live chart, meter
config.js    the one setting: where the API lives
favicon.svg, apple-touch-icon.png   tab and home-screen icons
og.png       1200x630 picture shown when the link is shared in a chat app
```

The `og:image` address in `index.html` is absolute (chat apps need that). If you host the site somewhere else, change it to your own address.

## Tests

The heart maths (packet parsing, features that match the training code, the one-minute window, the simulator) has plain Node tests in `../tests/`:

```powershell
node --test tests/
```

Run that from the repository root. The Bluetooth and simulator flows were also checked in a real browser with a fake Bluetooth band; a real band has not been tried.

If the page shows "Cannot reach the API" or "The server did not answer", the backend is not running or `API_URL` is wrong.

# Stress Level Detector: Frontend (plain HTML/CSS/JS)

A static website with three tabs. It has no build step and no dependencies. All the ML runs in the backend.

- **Live check**: 11 sliders grouped by signal. Drag a slider, or click its number and type an exact value. Small dots show where a typical Low, Medium and High window sits, the closest one to your value is ringed, and a line says how many signals are closest to which state (a plain description of the sliders, not the model's answer). Pick a typical window or a random one, and the page shows a stress meter (Low at the left end, High at the right end, one position blended from the three class probabilities), the three class probabilities, a short piece of advice, a SHAP picture of why, and a small chart of your recent checks. "Copy link to this window" puts the 11 values in the address, so anyone who opens it sees the same window.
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
config.js    the one setting: where the API lives
favicon.svg, apple-touch-icon.png   tab and home-screen icons
og.png       1200x630 picture shown when the link is shared in a chat app
```

The `og:image` address in `index.html` is absolute (chat apps need that). If you host the site somewhere else, change it to your own address.

If the page shows "Cannot reach the API" or "The server did not answer", the backend is not running or `API_URL` is wrong.

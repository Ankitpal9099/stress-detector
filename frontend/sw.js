"use strict";
// Service worker: lets the browser install the site as an app and open it again quickly.
// Network first: while online you always get the newest files (so a new deploy shows up at once; "no-cache" makes the
// browser ask the server each time instead of trusting its own copy). The saved copy is only used when the network
// fails. Calls to the API (another address) are never touched.
const CACHE = "stress-shell-v1";
const SHELL = ["./", "index.html", "style.css", "theme.js", "config.js", "hrv.js", "app.js", "band.js", "pwa.js",
  "manifest.json", "favicon.svg", "apple-touch-icon.png", "icon-192.png", "icon-512.png"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", (e) => {
  e.waitUntil(caches.keys()
    .then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener("fetch", (e) => {
  const req = e.request;
  if (req.method !== "GET" || new URL(req.url).origin !== self.location.origin) return;
  e.respondWith(
    fetch(req, { cache: "no-cache" }).then((res) => {
      if (res.status === 200) { const copy = res.clone(); caches.open(CACHE).then((c) => c.put(req, copy)); }
      return res;
    }).catch(() => caches.match(req, { ignoreSearch: true })
      .then((hit) => hit || (req.mode === "navigate" ? caches.match("index.html") : Response.error()))),
  );
});

"use strict";
// Makes the site installable: registers the service worker and shows an "Install app" button when the browser offers one.
(() => {
  const btn = document.getElementById("install");
  let offer = null;
  window.addEventListener("beforeinstallprompt", (e) => {
    e.preventDefault();   // keep the browser's own mini bar away; our button asks instead
    offer = e;
    btn.hidden = false;
  });
  btn.addEventListener("click", async () => {
    if (!offer) return;
    const e = offer;
    offer = null;         // an offer can be used once; the browser sends a new one later if needed
    btn.hidden = true;
    e.prompt();
    try { await e.userChoice; } catch (_) { /* closed without choosing */ }
  });
  window.addEventListener("appinstalled", () => { offer = null; btn.hidden = true; });
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => { navigator.serviceWorker.register("sw.js").catch(() => { /* the site works without it */ }); });
  }
})();

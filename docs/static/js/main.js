// FactorDP project page: theme toggle, top bar, outline highlighting, video players, galleries, BibTeX copy.
(function () {
  "use strict";
  var root = document.documentElement;

  // ------------------------------------------------------------ theme
  function storedTheme() {
    try { return localStorage.getItem("factordp-theme"); } catch (e) { return null; }
  }
  function currentTheme() {
    var t = root.getAttribute("data-theme");
    if (t) return t;
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  var saved = storedTheme();
  if (saved === "dark" || saved === "light") root.setAttribute("data-theme", saved);
  document.querySelectorAll("[data-theme-toggle]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var next = currentTheme() === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("factordp-theme", next); } catch (e) { /* private mode */ }
      btn.setAttribute("aria-label", next === "dark" ? "Switch to light theme" : "Switch to dark theme");
    });
  });

  // ------------------------------------------------------------ top bar
  var topbar = document.querySelector(".topbar");
  var hero = document.querySelector(".hero");
  function onScroll() {
    var limit = hero ? hero.offsetHeight - 70 : 40;
    topbar.setAttribute("data-scrolled", window.scrollY > limit ? "true" : "false");
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // ------------------------------------------------------------ outline highlighting
  var links = Array.prototype.slice.call(document.querySelectorAll(".outline a"));
  var targets = links.map(function (a) { return document.querySelector(a.getAttribute("href")); });
  function highlight() {
    var idx = 0;
    targets.forEach(function (t, i) { if (t && t.getBoundingClientRect().top < 140) idx = i; });
    links.forEach(function (a, i) { a.setAttribute("aria-current", i === idx ? "true" : "false"); });
  }
  if (links.length) { window.addEventListener("scroll", highlight, { passive: true }); highlight(); }

  // ------------------------------------------------------------ video players
  var ICON_PAUSE = '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="5" width="4" height="14"/><rect x="14" y="5" width="4" height="14"/></svg>';
  var ICON_PLAY = '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 5v14l12-7z"/></svg>';
  var ICON_FULL = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/></svg>';

  function setupPlayer(wrap) {
    var v = wrap.querySelector("video");
    if (!v || wrap.dataset.ready) return;
    wrap.dataset.ready = "1";
    var bar = document.createElement("div");
    bar.className = "video-player__bar";
    bar.innerHTML = '<button type="button" class="vp-play" aria-label="Pause">' + ICON_PAUSE + '</button>' +
      '<input class="video-player__scrub" type="range" min="0" max="1000" value="0" aria-label="Seek">' +
      '<button type="button" class="vp-speed" aria-label="Playback speed">1×</button>' +
      '<button type="button" class="vp-full" aria-label="Fullscreen">' + ICON_FULL + '</button>';
    wrap.appendChild(bar);
    var play = bar.querySelector(".vp-play"), scrub = bar.querySelector(".video-player__scrub");
    var speed = bar.querySelector(".vp-speed"), full = bar.querySelector(".vp-full");
    var rates = [1, 2, 0.5], ri = 0, userPaused = false;
    function sync() {
      play.innerHTML = v.paused ? ICON_PLAY : ICON_PAUSE;
      play.setAttribute("aria-label", v.paused ? "Play" : "Pause");
    }
    play.addEventListener("click", function () {
      if (v.paused) { userPaused = false; v.play(); } else { userPaused = true; v.pause(); }
    });
    v.addEventListener("play", sync);
    v.addEventListener("pause", sync);
    v.addEventListener("timeupdate", function () {
      if (v.duration) scrub.value = Math.round(1000 * v.currentTime / v.duration);
    });
    scrub.addEventListener("input", function () {
      if (v.duration) v.currentTime = v.duration * scrub.value / 1000;
    });
    speed.addEventListener("click", function () {
      ri = (ri + 1) % rates.length;
      v.playbackRate = rates[ri];
      speed.textContent = rates[ri] + "×";
    });
    full.addEventListener("click", function () {
      var el = wrap;
      if (document.fullscreenElement) document.exitFullscreen();
      else if (el.requestFullscreen) el.requestFullscreen();
      else if (v.webkitEnterFullscreen) v.webkitEnterFullscreen();
    });
    // play only while visible
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (entries) {
        entries.forEach(function (e) {
          if (e.isIntersecting && !userPaused) { var p = v.play(); if (p && p.catch) p.catch(function () {}); }
          else if (!e.isIntersecting) v.pause();
        });
      }, { threshold: 0.25 }).observe(v);
    }
    sync();
  }
  document.querySelectorAll(".video-player").forEach(setupPlayer);

  // ------------------------------------------------------------ galleries: thumbnails swap the main video
  document.querySelectorAll("[data-gallery]").forEach(function (demo) {
    var v = demo.querySelector(".video-player video");
    var note = demo.querySelector("[data-gallery-note]");
    var title = demo.querySelector("[data-gallery-title]");
    demo.querySelectorAll(".demo__thumb").forEach(function (th) {
      th.addEventListener("click", function () {
        demo.querySelectorAll(".demo__thumb").forEach(function (o) { o.setAttribute("data-active", "false"); });
        th.setAttribute("data-active", "true");
        v.setAttribute("poster", th.dataset.poster || "");
        v.src = th.dataset.src;
        v.load();
        var p = v.play(); if (p && p.catch) p.catch(function () {});
        if (note && th.dataset.note) note.innerHTML = th.dataset.note;
        if (title && th.dataset.title) title.textContent = th.dataset.title;
      });
    });
  });

  // ------------------------------------------------------------ BibTeX copy
  document.querySelectorAll(".bibtex__copy").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var text = btn.parentElement.querySelector("pre").innerText;
      function done() { btn.textContent = "Copied"; setTimeout(function () { btn.textContent = "Copy"; }, 1600); }
      if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, function () {});
    });
  });

  // ------------------------------------------------------------ math
  if (window.katex) {
    document.querySelectorAll("[data-tex]").forEach(function (el) {
      try {
        window.katex.render(el.getAttribute("data-tex"), el, { displayMode: el.classList.contains("math"), throwOnError: false });
      } catch (e) { el.textContent = el.getAttribute("data-tex"); }
    });
  }
})();

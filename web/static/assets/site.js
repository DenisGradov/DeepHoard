// deephoard.org: the copy buttons and the notice about stored data. No analytics, no cookies of our own.
(function () {
  "use strict";
  var root = document.documentElement;
  root.classList.add("js");

  function store(key, value) {
    try {
      if (value === undefined) return localStorage.getItem(key);
      localStorage.setItem(key, value);
    } catch (e) { /* private mode: the notice is simply shown again */ }
    return null;
  }

  document.querySelectorAll(".copy").forEach(function (b) {
    var label = b.textContent;
    b.addEventListener("click", function () {
      var text = b.getAttribute("data-copy");
      var done = function () {
        b.textContent = b.getAttribute("data-done");
        setTimeout(function () { b.textContent = label; }, 1600);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, function () {});
      } else {
        var r = document.createRange();
        r.selectNodeContents(b.parentNode.querySelector("code"));
        var s = getSelection();
        s.removeAllRanges();
        s.addRange(r);
        try { document.execCommand("copy"); done(); } catch (e) {}
      }
    });
  });

  // theme: as in the system by default; a click goes system -> light -> dark -> system
  var tb = document.getElementById("theme");
  if (tb) {
    var order = ["auto", "light", "dark"];
    var cur = function () { var t = root.getAttribute("data-theme"); return t === "light" || t === "dark" ? t : "auto"; };
    var show = function () { tb.title = tb.getAttribute("data-" + cur()); tb.setAttribute("aria-label", tb.title); };
    tb.hidden = false;
    show();
    tb.addEventListener("click", function () {
      var next = order[(order.indexOf(cur()) + 1) % 3];
      if (next === "auto") root.removeAttribute("data-theme"); else root.setAttribute("data-theme", next);
      try { if (next === "auto") localStorage.removeItem("dh-theme"); else localStorage.setItem("dh-theme", next); } catch (e) {}
      show();
    });
  }

  // the download page: which system this is; on Windows the archive starts downloading by itself, once per visit
  var dl = document.getElementById("dl-auto");
  if (dl) {
    var ua = navigator.userAgent || "";
    var pf = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || "";
    var os = /Android|iPhone|iPad|iPod/i.test(ua) || (/Mac/i.test(pf) && navigator.maxTouchPoints > 1) ? "mobile"
      : /Win/i.test(pf) || /Windows/i.test(ua) ? "windows"
      : /Mac/i.test(pf) || /Macintosh/i.test(ua) ? "mac"
      : /Linux|X11|CrOS/i.test(pf + ua) ? "linux" : "unknown";
    var msg = document.getElementById("dl-msg");
    msg.textContent = dl.getAttribute("data-" + (os === "windows" ? "win" : os));
    var card = document.querySelector('.os article[data-os="' + os + '"]');
    if (card) { card.classList.add("yours"); card.setAttribute("data-yours", dl.getAttribute("data-yours")); }
    if (os === "windows") {
      var zip = dl.getAttribute("data-zip");
      var p2 = document.createElement("p");
      p2.className = "sub";
      p2.textContent = dl.getAttribute("data-win_next") + " ";
      var again = document.createElement("a");
      again.href = zip;
      again.textContent = dl.getAttribute("data-win_retry");
      p2.appendChild(again);
      dl.appendChild(p2);
      var started = false;
      try { started = sessionStorage.getItem("dh-dl") === "1"; sessionStorage.setItem("dh-dl", "1"); } catch (e) {}
      if (!started && !navigator.webdriver) setTimeout(function () { location.href = zip; }, 900);
    }
  }

  // the About page: mark in the contents the section that is being read now
  var toc = [].slice.call(document.querySelectorAll(".toc a"));
  if (toc.length) {
    var secs = toc.map(function (a) { return document.getElementById(a.getAttribute("href").slice(1)); });
    var busy = false;
    var mark = function () {
      busy = false;
      var cur = 0;
      secs.forEach(function (s, i) { if (s && s.getBoundingClientRect().top <= 140) cur = i; });
      if (innerHeight + scrollY >= document.documentElement.scrollHeight - 4) cur = secs.length - 1;   // the end of the page
      toc.forEach(function (a, i) {
        a.classList.toggle("on", i === cur);
        if (i === cur) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current");
      });
    };
    addEventListener("scroll", function () { if (!busy) { busy = true; requestAnimationFrame(mark); } }, { passive: true });
    addEventListener("resize", mark);
    mark();
  }

  var bar = document.getElementById("consent");
  // on the main page the entry notice of the web version says the same and comes first
  if (bar && store("dh-consent") !== "1" && !(document.getElementById("gate") && store("dh-web-gate") !== "1")) {
    bar.hidden = false;
    document.getElementById("consent-ok").addEventListener("click", function () {
      store("dh-consent", "1");
      bar.hidden = true;
    });
  }
})();

// The entry to the web version: a notice that cannot be skipped (it closes only by its buttons) and a WebGPU check.
(function () {
  "use strict";
  var KEY = "dh-web-gate";
  var root = document.documentElement;
  var gate = document.getElementById("gate");
  var seen = false;
  try { seen = localStorage.getItem(KEY) === "1"; } catch (e) {}

  function done() {
    seen = true;
    root.classList.add("gate-seen");
    try { localStorage.setItem(KEY, "1"); localStorage.setItem("dh-consent", "1"); } catch (e) {}
    if (gate.open) gate.close();
  }

  if (seen) {
    root.classList.add("gate-seen");
  } else if (gate && typeof gate.showModal === "function") {
    gate.addEventListener("cancel", function (e) { e.preventDefault(); });          // Esc does not close it
    gate.addEventListener("close", function () { if (!seen) gate.showModal(); });    // nor does anything else
    document.getElementById("gate-ok").addEventListener("click", done);
    gate.showModal();
  }

  var out = document.getElementById("gpu-check");
  if (!out) return;
  function say(key, gpu) { out.textContent = out.getAttribute(key).replace("{gpu}", gpu || ""); }
  if (!navigator.gpu) { say("data-no"); return; }
  navigator.gpu.requestAdapter({ powerPreference: "high-performance" }).then(function (a) {
    if (!a) { say("data-no"); return; }
    var i = a.info || {};
    var name = i.description || [i.vendor, i.architecture].filter(Boolean).join(" ");
    if (name) say("data-ok", name); else say("data-ok-nogpu");
    // Chrome on a Windows laptop may pick the integrated card: say how to change that, unless the card is clearly a separate one
    if (/Windows/i.test(navigator.userAgent) && !/nvidia/i.test(name) && out.getAttribute("data-note")) {
      var n = document.createElement("span");
      n.className = "gpu-note";
      n.textContent = " " + out.getAttribute("data-note");
      out.appendChild(n);
    }
  }, function () { say("data-no"); });
})();

/* CleanPolicy shared script: theme (dark default, light option, remembered), navigation, footer and helpers.
   Each page sets <body data-page="home|how|demo|about|team"> and includes this script right after <body>'s content. */
(function () {
  var root = document.documentElement;
  var saved = null;
  try { saved = localStorage.getItem("cp-theme"); } catch (e) {}
  root.setAttribute("data-theme", saved === "light" ? "light" : "dark");

  var PAGES = [["home", "index.html", "Home"], ["how", "how-it-works.html", "How it works"], ["demo", "demo.html", "Demo"],
               ["about", "about.html", "About"], ["team", "team.html", "Team"]];
  var cur = document.body.getAttribute("data-page");
  var alone = document.body.hasAttribute("data-standalone");
  if (alone) PAGES = [];
  var mark = '<svg viewBox="0 0 20 20" aria-hidden="true"><rect x="1" y="1" width="8" height="8" rx="1.5" fill="var(--prob)"/>' +
    '<rect x="11" y="1" width="8" height="8" rx="1.5" fill="var(--cell)"/><rect x="1" y="11" width="8" height="8" rx="1.5" fill="var(--cell)"/>' +
    '<rect x="11" y="11" width="8" height="8" rx="1.5" fill="var(--fix)"/></svg>';
  var nav = document.createElement("nav");
  nav.className = "nav";
  nav.setAttribute("aria-label", "Main");
  nav.innerHTML = '<div class="wrap"><a class="brand" href="' + (alone ? "#" : "index.html") + '" aria-label="CleanPolicy home">' + mark + '<span class="t">CleanPolicy</span></a><div class="navr"><ul>' +
    PAGES.map(function (p) {
      return '<li><a class="l" href="' + p[1] + '"' + (p[0] === cur ? ' aria-current="page"' : "") + ">" + p[2] + "</a></li>";
    }).join("") + '</ul><div class="theme" role="group" aria-label="Color theme">' +
    '<button type="button" id="th-dark">Dark</button><button type="button" id="th-light">Light</button></div></div></div>';
  document.body.insertBefore(nav, document.body.firstChild);

  var listeners = [];
  function paint() {
    var t = root.getAttribute("data-theme");
    document.getElementById("th-dark").setAttribute("aria-pressed", t === "dark");
    document.getElementById("th-light").setAttribute("aria-pressed", t === "light");
  }
  function setTheme(t) {
    root.setAttribute("data-theme", t);
    try { localStorage.setItem("cp-theme", t); } catch (e) {}
    paint();
    listeners.forEach(function (fn) { try { fn(); } catch (e) {} });
  }
  document.getElementById("th-dark").onclick = function () { setTheme("dark"); };
  document.getElementById("th-light").onclick = function () { setTheme("light"); };
  paint();

  var foot = document.createElement("footer");
  foot.className = "foot";
  foot.innerHTML = '<div class="wrap"><p>CleanPolicy, a CS 654 Reinforcement Learning project at San Diego State University, Fall 2026.<br>' +
    "Anusha Karve, Atharva Pravin Hebare, Bhargav Shivbhakta, Mrudula Kulkarni, Vanshika Bohra.</p>" +
    "<p>Results come from held-out test data.</p></div>";
  document.body.appendChild(foot);

  var probe = document.createElement("i");
  probe.style.display = "none";
  document.body.appendChild(probe);
  window.CP = {
    color: function (token) { probe.style.color = "var(" + token + ")"; return getComputedStyle(probe).color; },
    esc: function (s) { return String(s).replace(/[&<>"']/g, function (c) { return "&#" + c.charCodeAt(0) + ";"; }); },
    pct: function (x, d) { return x == null ? "–" : (100 * x).toFixed(d || 0) + "%"; },
    onTheme: function (fn) { listeners.push(fn); },
    theme: function () { return root.getAttribute("data-theme"); }
  };
})();

(function () {
  document.documentElement.classList.add("js-ready");
  var el = document.getElementById("prediction-output");
  if (!el || typeof MutationObserver === "undefined") {
    return;
  }
  var panel = document.querySelector(".panel-results");
  var obs = new MutationObserver(function () {
    if (panel) {
      panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  });
  obs.observe(el, { childList: true, subtree: true, characterData: true });
})();

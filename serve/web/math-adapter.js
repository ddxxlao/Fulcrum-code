"use strict";
(function (root) {
  const OPTIONS = {output: "htmlAndMathml", trust: false, throwOnError: true, strict: "ignore", maxExpand: 1000, maxSize: 20};
  const adapter = {
    OPTIONS,
    async initialize() {
      if (root.katex && document.querySelector("link[data-katex-ready]")) return;
      const css = document.createElement("link"); css.rel = "stylesheet";
      css.href = "web/vendor/katex/dist/katex.min.css";
      const loaded = new Promise((resolve, reject) => { css.onload = resolve; css.onerror = reject; });
      document.head.append(css);
      await Promise.all([loaded, root.katex ? Promise.resolve() : root.HEROMath.script("web/vendor/katex/dist/katex.min.js")]);
      css.dataset.katexReady = "1";
    },
    async render(source, {display, signal}) {
      if (signal.aborted) return {ok: false, reason: "unavailable"};
      const element = document.createElement("span");
      try {
        root.katex.render(source, element, {...OPTIONS, displayMode: display, macros: {}});
        return {ok: true, element: element.firstElementChild};
      } catch (_) { return {ok: false, reason: "invalid"}; }
    },
  };
  root.HEROMathAdapter = adapter;
  if (typeof module !== "undefined" && module.exports) module.exports = adapter;
})(typeof globalThis !== "undefined" ? globalThis : this);

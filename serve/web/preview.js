"use strict";
(function (root) {
  const SANDBOX = {static: "", scripts: "allow-scripts"};
  const csp = (scripts) => "default-src 'none'; " + (scripts ? "script-src 'unsafe-inline'; " : "") +
    "style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'";
  const metaCsp = (scripts) => `<meta http-equiv="Content-Security-Policy" content="${csp(scripts)}">`;
  const SVG_NS = "http://www.w3.org/2000/svg";

  const safeInk = (ink) => (/^[#\w(),.\s%-]{1,40}$/.test(ink || "") ? ink : "CanvasText");
  const themeCss = (theme) => `html{color-scheme:${theme && theme.dark ? "dark" : "light"};color:${safeInk(theme && theme.ink)}}`;
  const frameHead = (css, scripts, theme) => `<!doctype html><html><head>${metaCsp(scripts)}<style>${themeCss(theme)}html,body{background:transparent;margin:0;height:100%}${css}</style></head><body>`;

  function svgImage(s, theme, env = root) {
    try {
      const doc = new env.DOMParser().parseFromString(/^<svg\b[^>]*\sxmlns\s*=/i.test(s) ? s : s.replace(/^<svg\b/i, `<svg xmlns="${SVG_NS}"`), "image/svg+xml");
      const r = doc.documentElement;
      if (doc.querySelector("parsererror") || r.namespaceURI !== SVG_NS || r.localName !== "svg") return null;
      const st = doc.createElementNS(SVG_NS, "style");
      st.textContent = `svg{color:${safeInk(theme && theme.ink)}}`;
      r.insertBefore(st, r.firstChild);
      const fill = !r.hasAttribute("width") && !r.hasAttribute("height");
      return `<img alt="" ${fill ? 'style="width:100%;height:100%;object-fit:contain" ' : ""}src="data:image/svg+xml;charset=utf-8,${encodeURIComponent(new env.XMLSerializer().serializeToString(doc))}">`;
    } catch (e) { return null; }
  }

  function previewDoc(lang, code, scripts, theme, env) {
    let s = String(code).trim();
    if (/^svg\b/i.test(lang) && /^<svg[\s>]/i.test(s)) {
      const img = scripts ? null : svgImage(s, theme, env);
      return frameHead("body{display:flex;align-items:center;justify-content:center}" + (img ? "img" : "svg") + "{max-width:100%;max-height:100%}", scripts, theme) +
             (img || s) + "</body></html>";
    }
    if (/^html?$/i.test(lang) && /^<[/a-z!]/i.test(s)) {
      s = s.replace(/<meta\b[^>]*\bhttp-equiv\s*=\s*["']?\s*refresh\b[^>]*>/gi, "");
      if (/^<!doctype\s+html/i.test(s)) return `<!doctype html><html><head>${metaCsp(scripts)}<style>${themeCss(theme)}</style></head>` + s.replace(/^<!doctype[^>]*>/i, "");
      return frameHead("", scripts, theme) + s + "</body></html>";
    }
    return null;
  }
  const kindOf = (lang) => (/^svg\b/i.test(lang) ? "svg" : "page");
  const canPreview = (lang, code) => {
    const s = String(code).trim();
    return (/^svg\b/i.test(lang) && /^<svg[\s>]/i.test(s)) || (/^html?$/i.test(lang) && /^<[/a-z!]/i.test(s));
  };

  function makeFrame(doc, {scripts = false, title = "", lang = ""} = {}, env = root) {
    const f = env.document.createElement("iframe");
    f.setAttribute("sandbox", scripts ? SANDBOX.scripts : SANDBOX.static);
    f.setAttribute("referrerpolicy", "no-referrer");
    f.setAttribute("allow", "");
    f.title = title; f.dataset.lang = lang;
    if (doc) { f.dataset.opened = "1"; if (scripts) f.dataset.scripts = "1"; f.srcdoc = doc; }
    return f;
  }

  const api = {SANDBOX, csp, metaCsp, previewDoc, svgImage, kindOf, canPreview, makeFrame, themeCss};
  root.HEROPreview = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

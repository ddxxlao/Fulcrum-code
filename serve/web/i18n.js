"use strict";
(function (root) {
  const LANGUAGES = [["en", "English"], ["de", "Deutsch"], ["fr", "Français"], ["es", "Español"], ["ja", "日本語"], ["ko", "한국어"],
                     ["pt", "Português"], ["ru", "Русский"], ["zh", "中文"]];
  let lang = "en", catalog = null, rules = null;

  const fill = (s, vars) => String(s).replace(/\{(\w+)\}/g, (m, k) => (vars && k in vars ? String(vars[k]) : m));
  function pick(entry, vars) {
    if (entry && typeof entry === "object") {
      const n = vars && vars.n != null ? Number(vars.n) : 1;
      let cat = "other";
      try { cat = (rules || new Intl.PluralRules(lang === "en" ? "en" : lang)).select(n); } catch (e) {}
      return entry[cat] != null ? entry[cat] : entry.other != null ? entry.other : entry.one;
    }
    return entry;
  }
  function tr(key, english, vars) {
    const own = catalog && Object.prototype.hasOwnProperty.call(catalog, key) ? catalog[key] : undefined;
    const text = pick(own != null ? own : english, vars);
    return fill(text == null ? key : text, vars);
  }

  const ATTRS = [["data-i18n", null], ["data-i18n-title", "title"], ["data-i18n-label", "aria-label"],
                 ["data-i18n-placeholder", "placeholder"]];
  function apply(scope) {
    const doc = scope || root.document;
    if (!doc || !doc.querySelectorAll) return;
    for (const [mark, attr] of ATTRS) {
      for (const el of doc.querySelectorAll(`[${mark}]`)) {
        const key = el.getAttribute(mark);
        const slot = "en_" + mark.replace(/[^a-z]/g, "");
        if (el.dataset[slot] === undefined) el.dataset[slot] = attr ? (el.getAttribute(attr) || "") : el.textContent;
        const text = tr(key, el.dataset[slot]);
        if (attr) el.setAttribute(attr, text); else el.textContent = text;
      }
    }
    if (root.document && root.document.documentElement) root.document.documentElement.lang = lang;
  }

  const known = (code) => LANGUAGES.some((l) => l[0] === code);
  async function setLanguage(code) {
    code = known(code) ? code : "en";
    let next = null;
    if (code !== "en") {
      try {
        const r = await root.fetch(`web/locales/${code}.json`);
        const j = r.ok ? await r.json() : null;
        if (j && typeof j === "object" && !Array.isArray(j)) next = j;
      } catch (e) {}
      if (!next) code = "en";
    }
    lang = code; catalog = next; rules = null;
    try { rules = new Intl.PluralRules(lang); } catch (e) {}
    apply();
    return lang;
  }

  const api = {LANGUAGES, tr, apply, setLanguage, get lang() { return lang; }, fill, pick};
  root.HEROI18n = api;
  root.tr = tr;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

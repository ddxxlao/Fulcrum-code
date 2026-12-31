"use strict";
(function (root) {
  function createChatStore({indexedDB: idb = root.indexedDB, onProblem = () => {}} = {}) {
    let db = null, told = false;
    const problem = (kind) => { if (!told) { told = true; onProblem(kind); } };

    function open() {
      return new Promise((resolve) => {
        let r;
        try { r = idb.open("hero", 1); } catch (e) { resolve(null); return; }
        r.onupgradeneeded = () => {
          const d = r.result;
          if (!d.objectStoreNames.contains("chats")) d.createObjectStore("chats", {keyPath: "id"});
        };
        r.onsuccess = () => resolve(r.result.objectStoreNames.contains("chats") ? r.result : null);
        r.onerror = () => resolve(null);
        r.onblocked = () => resolve(null);
      });
    }
    async function start() {
      db = await open();
      if (!db) problem("memory");
      return !!db;
    }
    function all() {
      return new Promise((resolve) => {
        if (!db) { resolve([]); return; }
        const req = db.transaction("chats", "readonly").objectStore("chats").getAll();
        req.onsuccess = () => resolve(req.result || []);
        req.onerror = () => resolve([]);
        req.transaction.onabort = () => resolve([]);
      });
    }
    function watch(t) {
      const warn = () => problem(t.error && t.error.name === "QuotaExceededError" ? "quota" : "failed");
      t.onerror = warn; t.onabort = warn;
    }
    function put(chat) {
      if (!db) return;
      const t = db.transaction("chats", "readwrite");
      t.objectStore("chats").put(chat);
      watch(t);
    }
    function remove(id) {
      if (!db) return;
      const t = db.transaction("chats", "readwrite");
      t.objectStore("chats").delete(id);
      watch(t);
    }
    return {start, all, put, remove, get usable() { return !!db; }};
  }
  const api = {createChatStore};
  root.HEROChatStore = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

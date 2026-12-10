/*
 * Minimal runtime of the matchup dashboard: calculations (dash.calc), drawings (dash.draw), parameters kept in the
 * address (#key=value...), datasets read from CSV files (gzip-compressed or not). Needs d3 v7.
 *
 *   dash.calc(id, {inputs: [ids of datasets or calculations], fn: (...inputs) => rows})
 *   dash.draw(id, (element) => ...)    draws every element with data-draw="id"; dash.draw(id) redraws them
 *   dash.data(id)                      {status: 'loading' | 'ok' | 'error', data}
 *   dash.params(), dash.setParams({...}), dash.resetParams(), dash.onData(fn)
 *   dash.start({datasets: {id: url}, defaults: {...}})
 */
(function () {
  'use strict';
  const calcs = new Map();
  const draws = new Map();
  const listeners = [];
  const loaded = new Map();     // dataset id -> {status, data}
  let results = new Map();      // calculation id -> {status, data}
  let defaults = {};
  let params = {};

  const LOADING = {status: 'loading', data: null};

  function typed(value, ref) {
    if (typeof ref === 'number') { const v = Number(value); return Number.isFinite(v) ? v : ref; }
    if (typeof ref === 'boolean') return value === 'true' || value === '1';
    return value;
  }

  function readHash() {
    const q = new URLSearchParams(location.hash.slice(1));
    const p = {...defaults};
    for (const [k, v] of q) if (k in defaults) p[k] = typed(v, defaults[k]);
    return p;
  }

  function writeHash() {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) if (k in defaults && v !== defaults[k]) q.set(k, String(v));
    const h = q.toString();
    history.replaceState(null, '', h ? `#${h}` : location.pathname + location.search);
  }

  function compute() {
    results = new Map();
    const run = (id) => {
      if (loaded.has(id)) return loaded.get(id);
      if (results.has(id)) return results.get(id);
      const spec = calcs.get(id);
      if (!spec) return {status: 'error', data: null};
      results.set(id, LOADING);  // guards against cycles
      const inputs = (spec.inputs || []).map(run);
      let out;
      if (inputs.some((d) => d.status === 'error')) out = {status: 'error', data: null};
      else if (inputs.some((d) => d.status !== 'ok')) out = LOADING;
      else {
        try { out = {status: 'ok', data: spec.fn(...inputs.map((d) => d.data))}; }
        catch (e) { console.error(`calculation ${id}:`, e); out = {status: 'error', data: null}; }
      }
      results.set(id, out);
      return out;
    };
    for (const id of calcs.keys()) run(id);
  }

  function redraw(id) {
    const fn = draws.get(id);
    if (!fn) return;
    for (const el of document.querySelectorAll(`[data-draw="${CSS.escape(id)}"]`)) {
      try { fn(el); } catch (e) { console.error(`drawing ${id}:`, e); }
    }
  }

  function update() {
    compute();
    for (const fn of listeners) { try { fn(); } catch (e) { console.error(e); } }
    for (const id of draws.keys()) redraw(id);
  }

  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

  async function fetchCsv(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const buf = await res.arrayBuffer();
    const b = new Uint8Array(buf, 0, 2);
    let text;
    if (b[0] === 0x1f && b[1] === 0x8b) {  // gzip, not decoded by the server
      const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
      text = await new Response(stream).text();
    } else {
      text = new TextDecoder().decode(buf);
    }
    return d3.csvParse(text);
  }

  window.dash = {
    // categorical colours: CSS variables, light and dark steps in the page style
    colors: ['--series-1', '--series-2', '--series-3', '--series-4', '--series-5', '--series-6'].map((v) => `var(${v})`),
    calc(id, spec) { calcs.set(id, spec); },
    draw(id, fn) { if (fn) draws.set(id, fn); else redraw(id); },
    data(id) { return loaded.get(id) || results.get(id) || LOADING; },
    params() { return params; },
    setParams(p) { params = {...params, ...p}; writeHash(); update(); },
    resetParams() { params = {...defaults}; writeHash(); update(); },
    onData(fn) { listeners.push(fn); },
    css,
    start({datasets, defaults: d}) {
      defaults = {...d};
      params = readHash();
      for (const id of Object.keys(datasets)) loaded.set(id, LOADING);
      update();
      for (const [id, url] of Object.entries(datasets)) {
        fetchCsv(url)
          .then((rows) => loaded.set(id, {status: 'ok', data: rows}))
          .catch((e) => { console.error(e); loaded.set(id, {status: 'error', data: null}); })
          .finally(update);
      }
      window.addEventListener('hashchange', () => { params = readHash(); update(); });
      let timer;
      const later = () => { clearTimeout(timer); timer = setTimeout(() => { for (const id of draws.keys()) redraw(id); }, 150); };
      window.addEventListener('resize', later);
      window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', later);
    },
  };
})();

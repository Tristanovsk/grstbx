/*
 * Minimal runtime of the matchup dashboard: calculations (dash.calc), drawings (dash.draw), parameters kept in the
 * address (#key=value...), datasets read from CSV files (gzip-compressed or not). Needs d3 v7.
 *
 *   dash.calc(id, {inputs: [ids of datasets or calculations], fn: (...inputs) => rows})
 *   dash.draw(id, (element) => ...)    draws every element with data-draw="id"; dash.draw(id) redraws them
 *   dash.data(id)                      {status: 'loading' | 'ok' | 'error', data}
 *   dash.params(), dash.setParams({...}), dash.resetParams(), dash.onData(fn)
 *   dash.start({datasets: {id: url}, defaults: {...}})
 *   dash.timings                       milliseconds of each calculation and drawing in the last update
 *
 * Only what is needed is done:
 * - a calculation runs when something asks for its data, and again only when the parameters or the data it read
 *   change (it records them while it runs);
 * - a drawing runs when its element is on the screen or near it (the others wait until they are scrolled to), and
 *   again only when what it read changes, the window is resized or the theme changes;
 * - an update runs at the next frame: the control that changed responds at once, and quick changes make one update.
 */
(function () {
  'use strict';
  const calcs = new Map();
  const draws = new Map();
  const listeners = [];
  const loaded = new Map();     // dataset id -> {status, data}
  const results = new Map();    // calculation id -> {status, data}
  const calcDeps = new Map();   // calculation id -> {inputs: [results], params: {key: value}}
  const checked = new Map();    // calculation id -> generation in which its inputs and parameters were checked
  const drawDeps = new Map();   // drawing id -> {params: {key: value}, data: Map(id -> result)}
  const visible = new Set();    // elements on the screen or near it
  const timings = {};
  let generation = 0;           // changes with the parameters and the data
  let defaults = {};
  let params = {};
  let tracking = null;          // {params: Map, data: Map} while a calculation or a drawing runs

  const LOADING = {status: 'loading', data: null};
  const ERROR = {status: 'error', data: null};

  const paramsProxy = new Proxy({}, {
    get(_, key) { const v = params[key]; if (tracking && typeof key === 'string') tracking.params.set(key, v); return v; },
    has(_, key) { return key in params; },
    ownKeys() { return Reflect.ownKeys(params); },
    getOwnPropertyDescriptor(_, key) { return Object.getOwnPropertyDescriptor(params, key); },
  });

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

  const sameParams = (rec) => Object.entries(rec).every(([k, v]) => params[k] === v);

  // result of a calculation, computed on demand and reused while its inputs and parameters are the same
  const running = new Set();
  function ensure(id) {
    if (loaded.has(id)) return loaded.get(id);
    const spec = calcs.get(id);
    if (!spec || running.has(id)) return ERROR;
    if (checked.get(id) === generation) return results.get(id);
    running.add(id);
    try {
      const inputs = (spec.inputs || []).map(ensure);
      const prev = calcDeps.get(id);
      if (prev && prev.inputs.length === inputs.length && prev.inputs.every((d, i) => d === inputs[i]) && sameParams(prev.params)) {
        return results.get(id);
      }
      let out;
      const rec = {params: new Map(), data: new Map()};
      if (inputs.some((d) => d.status === 'error')) out = ERROR;
      else if (inputs.some((d) => d.status !== 'ok')) out = LOADING;
      else {
        const outer = tracking; tracking = rec;
        const t0 = performance.now();
        try { out = {status: 'ok', data: spec.fn(...inputs.map((d) => d.data))}; }
        catch (e) { console.error(`calculation ${id}:`, e); out = ERROR; }
        finally { tracking = outer; timings[`calc ${id}`] = performance.now() - t0; }
      }
      results.set(id, out);
      calcDeps.set(id, {inputs, params: Object.fromEntries(rec.params)});
      return out;
    } finally {
      checked.set(id, generation);
      running.delete(id);
    }
  }

  const elementsOf = (id) => document.querySelectorAll(`[data-draw="${CSS.escape(id)}"]`);

  function redraw(id, force) {
    const fn = draws.get(id);
    if (!fn) return;
    const els = [...elementsOf(id)];
    if (!els.some((el) => visible.has(el))) {   // drawn when scrolled to
      if (force) drawDeps.delete(id);
      return;
    }
    const prev = drawDeps.get(id);
    if (!force && prev && sameParams(prev.params) && [...prev.data].every(([k, d]) => dash.data(k) === d)) return;
    const rec = {params: new Map(), data: new Map()};
    const outer = tracking; tracking = rec;
    const t0 = performance.now();
    try {
      for (const el of els) {
        try { fn(el); } catch (e) { console.error(`drawing ${id}:`, e); }
      }
    } finally { tracking = outer; timings[`draw ${id}`] = performance.now() - t0; }
    drawDeps.set(id, {params: Object.fromEntries(rec.params), data: rec.data});
  }

  function update(force) {
    generation++;
    for (const k of Object.keys(timings)) delete timings[k];
    for (const fn of listeners) { try { fn(); } catch (e) { console.error(e); } }
    for (const id of draws.keys()) redraw(id, force);
  }

  let pending = 0;
  function schedule() {
    if (pending) return;
    pending = requestAnimationFrame(() => { pending = 0; update(false); });
  }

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
    draw(id, fn) { if (fn) draws.set(id, fn); else redraw(id, true); },
    data(id) {
      const d = loaded.get(id) || ensure(id);
      if (tracking) tracking.data.set(id, d);
      return d;
    },
    params() { return paramsProxy; },
    setParams(p) { params = {...params, ...p}; writeHash(); schedule(); },
    resetParams() { params = {...defaults}; writeHash(); schedule(); },
    onData(fn) { listeners.push(fn); },
    timings,
    start({datasets, defaults: d}) {
      defaults = {...d};
      params = readHash();
      for (const id of Object.keys(datasets)) loaded.set(id, LOADING);
      // the drawings near the screen: one screen above and below
      const observer = new IntersectionObserver((entries) => {
        const ids = new Set();
        for (const e of entries) {
          if (e.isIntersecting) { visible.add(e.target); ids.add(e.target.dataset.draw); } else visible.delete(e.target);
        }
        for (const id of ids) redraw(id, false);
      }, {rootMargin: '100% 0px 100% 0px'});
      for (const id of draws.keys()) for (const el of elementsOf(id)) observer.observe(el);
      update(true);
      for (const [id, url] of Object.entries(datasets)) {
        fetchCsv(url)
          .then((rows) => loaded.set(id, {status: 'ok', data: rows}))
          .catch((e) => { console.error(e); loaded.set(id, ERROR); })
          .finally(schedule);
      }
      // printing: every drawing, also those never scrolled to
      window.addEventListener('beforeprint', () => {
        for (const id of draws.keys()) for (const el of elementsOf(id)) visible.add(el);
        update(false);
      });
      window.addEventListener('hashchange', () => { params = readHash(); schedule(); });
      let timer;
      const later = () => { clearTimeout(timer); timer = setTimeout(() => update(true), 150); };
      window.addEventListener('resize', later);
      window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', later);
    },
  };
})();

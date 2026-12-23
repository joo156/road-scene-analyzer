() => {
  /* Road Scene Analyzer UI motion layer (launch(js=...)). Purely cosmetic and optional: every feature works
     without it. It (1) drives the header status pill and the busy skeletons from Gradio's own progress
     trackers, (2) counts KPI numbers up, (3) replays a reveal animation when a result image changes,
     (4) lights the drop zone while a file is dragged over the window, (5) moves a soft spotlight under the
     pointer on cards. Any error is caught and logged; nothing here can break the app.
     Cost: nothing runs on its own. Each DOM change is sorted into the one job it concerns (Gradio's frequent
     progress text updates concern none), the spotlight listens only while the pointer is on a card and at
     most ~30 times a second, and all of it stops while the tab is hidden. */
  const RSA = (window.__rsaUI = window.__rsaUI || {});
  if (RSA.started) return;
  RSA.started = true;
  const safe = (fn) => { try { fn(); } catch (e) { if (window.console) console.warn('[rsa-ui]', e); } };
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const reduced = () => !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);
  const TRACKER = '[data-testid="status-tracker"]';

  /* ---- 1. busy / done state ------------------------------------------------------------------------ */
  const isBusy = (scope) => !!scope && $$(TRACKER, scope).some(
    (el) => !el.classList.contains('hide') && !el.querySelector('.error, .validation-error'));
  let idleTimer = 0;
  const setPill = (state, text) => {
    const pill = $('#rsa-pill');
    if (!pill || (pill.dataset.state === state && pill.dataset.text === text)) return;
    pill.dataset.state = state;
    pill.dataset.text = text;
    const t = pill.querySelector('.rsa-pill-text');
    if (t) t.textContent = text;
  };
  const checkBusy = () => {
    const img = isBusy($('#rsa-tab-image')), vid = isBusy($('#rsa-tab-video')), thm = isBusy($('#rsa-tab-thermal'));
    if (img || vid || thm) {
      if (idleTimer) { clearTimeout(idleTimer); idleTimer = 0; }
      if (!RSA.t0) RSA.t0 = performance.now();
      document.body.classList.toggle('rsa-busy-image', img);
      document.body.classList.toggle('rsa-busy-video', vid);
      document.body.classList.toggle('rsa-busy-thermal', thm);
      setPill('busy', vid && !img && !thm ? 'Processing video' : 'Analyzing');
    } else if (RSA.t0 && !idleTimer) {
      /* chained steps (normalize, then analyze) leave short gaps: only call it done after a quiet moment */
      idleTimer = setTimeout(() => {
        idleTimer = 0;
        if (isBusy($('#rsa-tab-image')) || isBusy($('#rsa-tab-video')) || isBusy($('#rsa-tab-thermal'))) return;
        const s = Math.max(0, performance.now() - RSA.t0 - 400) / 1000;
        RSA.t0 = 0;
        document.body.classList.remove('rsa-busy-image', 'rsa-busy-video', 'rsa-busy-thermal');
        setPill('done', 'Done in ' + (s < 10 ? s.toFixed(1) : Math.round(s)) + ' s');
      }, 400);
    }
  };

  /* ---- 2. KPI count-up ----------------------------------------------------------------------------- */
  const countUps = () => {
    $$('.rsa-num[data-count]:not([data-counted])').forEach((el) => {
      el.dataset.counted = '1';
      const end = parseFloat(el.dataset.count), dec = parseInt(el.dataset.decimals || '0', 10) || 0;
      if (!isFinite(end) || end <= 0 || reduced()) return;
      const dur = 650, t0 = performance.now();
      const step = (t) => {
        const p = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - p, 3);
        el.textContent = p < 1 ? (end * e).toFixed(dec) : el.dataset.count;
        if (p < 1) requestAnimationFrame(step);
      };
      el.textContent = (0).toFixed(dec);
      requestAnimationFrame(step);
    });
  };

  /* ---- 3. reveal a result image when its source changes --------------------------------------------- */
  const seen = new WeakMap();
  const reveals = () => {
    $$('.rsa-card img, .rsa-card video').forEach((m) => {
      const src = m.getAttribute('src') || '';
      if (!src || seen.get(m) === src) return;
      seen.set(m, src);
      const block = m.closest('.block');
      if (!block || reduced()) return;
      block.classList.remove('rsa-reveal');
      void block.offsetWidth; /* restart the animation */
      block.classList.add('rsa-reveal');
    });
  };

  /* ---- scheduler: DOM changes -> only the jobs they concern, at most once a frame -------------------- */
  const BUSY = 1, COUNT = 2, REVEAL = 4, ALL = 7;
  let want = 0, queued = false;
  const run = () => {
    queued = false;
    const w = want;
    want = 0;
    if (w & BUSY) safe(checkBusy);
    if (w & COUNT) safe(countUps);
    if (w & REVEAL) safe(reveals);
  };
  const schedule = (bits) => {
    want |= bits;
    if (queued || !want || document.hidden) return;
    queued = true;
    requestAnimationFrame(run);
  };
  const has = (n, sel) => n.nodeType === 1 && (n.matches(sel) || !!n.querySelector(sel));
  const classify = (records) => {
    let bits = 0;
    for (const r of records) {
      const t = r.target;
      if (r.type === 'attributes') {
        if (r.attributeName === 'src') { if (t.tagName === 'IMG' || t.tagName === 'VIDEO') bits |= REVEAL; }
        else if (t.matches && t.matches(TRACKER)) bits |= BUSY;      /* a progress overlay shows or hides */
      } else if (t.closest && t.closest(TRACKER)) {
        /* progress text, timer and bar inside an overlay: Gradio's frequent updates; only an error matters */
        for (const n of r.addedNodes) if (has(n, '.error, .validation-error')) bits |= BUSY;
      } else {
        for (const n of r.addedNodes) {
          if (n.nodeType !== 1) continue;
          if (has(n, TRACKER)) bits |= BUSY;
          if (has(n, '.rsa-num')) bits |= COUNT;
          if (has(n, 'img, video')) bits |= REVEAL;
        }
        for (const n of r.removedNodes) if (has(n, TRACKER)) bits |= BUSY;
      }
      if (bits === ALL) break;
    }
    return bits;
  };
  const mo = new MutationObserver((records) => safe(() => schedule(classify(records))));
  const watch = () => mo.observe(document.body, {
    subtree: true, childList: true, attributes: true, attributeFilter: ['class', 'src'] });
  safe(watch);
  schedule(ALL);

  /* ---- 4. drag-over glow on the drop zones ---------------------------------------------------------- */
  let depth = 0;
  const hasFiles = (e) => !!(e.dataTransfer && Array.from(e.dataTransfer.types || []).indexOf('Files') >= 0);
  const clearDrag = () => {
    depth = 0;
    document.body.classList.remove('rsa-dragging');
    $$('.rsa-drag').forEach((z) => z.classList.remove('rsa-drag'));
  };
  window.addEventListener('dragenter', (e) => safe(() => {
    if (!hasFiles(e)) return;
    depth += 1;
    document.body.classList.add('rsa-dragging');
  }));
  window.addEventListener('dragleave', () => safe(() => { depth = Math.max(0, depth - 1); if (!depth) clearDrag(); }));
  window.addEventListener('drop', () => safe(clearDrag), true);
  window.addEventListener('dragend', () => safe(clearDrag));
  let dragZone = null;
  document.addEventListener('dragover', (e) => safe(() => {
    const zone = e.target && e.target.closest ? e.target.closest('.rsa-drop') : null;
    if (zone === dragZone && (!zone || zone.classList.contains('rsa-drag'))) return;   /* fires every ~50 ms */
    dragZone = zone;
    $$('.rsa-drag').forEach((z) => { if (z !== zone) z.classList.remove('rsa-drag'); });
    if (zone) zone.classList.add('rsa-drag');
  }), true);

  /* ---- 5. pointer spotlight on cards ---------------------------------------------------------------- */
  /* pointerover (once per element entered) finds the card under the pointer; pointermove is listened to
     only while that is a card, and the light moves at most every SPOT_MS */
  const SPOT_MS = 32;
  let card = null, px = 0, py = 0, spotTimer = 0, lastPaint = 0, moving = false;
  const paint = () => {
    spotTimer = 0;
    if (!card || !card.isConnected) return;
    lastPaint = performance.now();
    const r = card.getBoundingClientRect();
    card.style.setProperty('--mx', (px - r.left).toFixed(0) + 'px');
    card.style.setProperty('--my', (py - r.top).toFixed(0) + 'px');
  };
  const onMove = (e) => {
    px = e.clientX; py = e.clientY;
    if (!spotTimer) spotTimer = setTimeout(() => safe(paint), Math.max(0, SPOT_MS - (performance.now() - lastPaint)));
  };
  const listenMove = (on) => {
    if (on === moving) return;
    moving = on;
    if (on) document.addEventListener('pointermove', onMove, { passive: true });
    else document.removeEventListener('pointermove', onMove);
  };
  document.addEventListener('pointerover', (e) => safe(() => {
    const el = e.pointerType !== 'touch' && e.target && e.target.closest ? e.target.closest('.rsa-kpi, .rsa-card') : null;
    if (el !== card) { card = el; if (el) onMove(e); }
    listenMove(!!el);
  }), { passive: true });
  document.documentElement.addEventListener('pointerleave', () => safe(() => { card = null; listenMove(false); }));

  /* ---- hidden tab: stop everything; catch up once on return ----------------------------------------- */
  /* (pointer events do not reach a hidden tab, so the spotlight only needs its pending update dropped) */
  document.addEventListener('visibilitychange', () => safe(() => {
    if (document.hidden) {
      mo.disconnect();
      if (spotTimer) { clearTimeout(spotTimer); spotTimer = 0; }
    } else {
      watch();
      schedule(ALL);
    }
  }));
}

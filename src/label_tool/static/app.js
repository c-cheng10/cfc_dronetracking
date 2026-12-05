'use strict';
// Drone labeller (docs/LABEL_TOOL.md). Every time here is seconds from the event recording's first event.
// Keyframes: {id, t, box: [x1, y1, x2, y2]} in event pixels, or {id, t, out: true} (the drone is gone from t).
// Between two box keyframes the box moves linearly; after a run's last box it holds until an "out" or the end.

const $ = id => document.getElementById(id);
const CHUNK_US = 500000;
const CACHE_BYTES = 300e6;
const ON = 0xffebebeb, OFF = 0xffc87828, BG = 0xff141414;      // ABGR: white, rgb(40,120,200), near black
const HEADER = 132, RULER = 24, GAP = 6;
const TRACKS = [{id: 'events', name: 'V1  Events', h: 44}, {id: 'phone', name: 'V2  iPhone', h: 40},
                {id: 'labels', name: 'L1  Drone box', h: 50}];

let S;   // session, from /api/session
let P;   // project: what is saved
const st = {
  t: 0, playing: false, rate: 1, lastNow: 0,
  view: {s: 1, ox: 0, oy: 0, fit: true},
  tool: 'select', sel: new Set(), selClip: -1,
  undo: [], redo: [], coalesce: {kind: null, time: 0},
  drag: null, tdrag: null, mouse: null, tmouseX: null,
  dirty: false,
};
const tl = {t0: 0, pps: 1};

const stage = $('stage'), ann = $('ann'), actx = ann.getContext('2d');
const evCanvas = $('events'), evCtx = evCanvas.getContext('2d');
const vid = $('phone'), frameImg = $('phoneFrame');
const tlc = $('timeline'), tctx = tlc.getContext('2d');
let img, px, counts, rateLogMax = 1;

// ------------------------------------------------------------------ small helpers
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const fps = () => P.view.fps;
const snapFrame = t => Math.round(t * fps()) / fps();
const roundUs = t => Math.round(t * 1e6) / 1e6;
const clampT = t => clamp(t, 0, S.duration_s);
const pad = (n, w = 2) => String(n).padStart(w, '0');
function fmtT(t) {
  const s = Math.abs(t), m = Math.floor(s / 60);
  return (t < 0 ? '-' : '') + m + ':' + pad((s - m * 60).toFixed(3), 6);
}
function clockStr(t) {
  const d = new Date(Date.parse(S.clock_start) + t * 1000);
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}.${pad(d.getMilliseconds(), 3)}`;
}
function lowerBound(a, v) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const m = (lo + hi) >>> 1; if (a[m] < v) lo = m + 1; else hi = m; }
  return lo;
}
const hasVideo = () => !!S.video;
const aligning = () => hasVideo() && !P.align.locked;
function inCut(t) { return S.cuts_s.find(([a, b]) => t >= a && t < b); }

// ------------------------------------------------------------------ keyframes
function boxAt(t) {
  const K = P.keyframes;
  let lo = 0, hi = K.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (K[m].t <= t + 1e-7) lo = m + 1; else hi = m; }
  const i = lo - 1;
  if (i < 0 || K[i].out) return null;
  const a = K[i], b = K[i + 1];
  const kf = Math.abs(a.t - t) < 1e-6 ? a : null;
  if (b && !b.out) {
    const u = (t - a.t) / (b.t - a.t);
    return {box: a.box.map((v, j) => v + (b.box[j] - v) * u), kf, kind: kf ? 'keyframe' : 'interpolated', prev: a, next: b};
  }
  return {box: a.box.slice(), kf, kind: kf ? 'keyframe' : 'held', prev: a, next: b || null};
}

function computeRuns() {
  const runs = [];
  let cur = null;
  for (const k of P.keyframes) {
    if (k.out) { if (cur) { cur.end = k.t; cur.ids.push(k.id); cur.closed = true; runs.push(cur); cur = null; } }
    else if (!cur) cur = {start: k.t, end: S.duration_s, ids: [k.id], closed: false};
    else cur.ids.push(k.id);
  }
  if (cur) runs.push(cur);
  return runs;
}

function normalize(preferId) {
  const K = P.keyframes.map(k => ({...k, t: roundUs(k.t)}));
  K.sort((a, b) => a.t - b.t || (a.id === preferId) - (b.id === preferId));
  const dedup = [];
  for (const k of K) {
    const last = dedup[dedup.length - 1];
    if (last && k.t - last.t < 1e-4) dedup[dedup.length - 1] = last.id === preferId ? last : k;
    else dedup.push(k);
  }
  const out = [];
  let shown = false;
  for (const k of dedup) {
    if (k.out) { if (shown) { out.push(k); shown = false; } }
    else { k.box = k.box.map(v => Math.round(v * 10) / 10); out.push(k); shown = true; }
  }
  P.keyframes = out;
}

const newId = () => P.keyframes.reduce((m, k) => Math.max(m, k.id), 0) + 1;
const kfAt = t => P.keyframes.find(k => Math.abs(k.t - t) < 0.25 / fps());

function setBoxAt(t, box) {
  t = clampT(snapFrame(t));
  box = [Math.min(box[0], box[2]), Math.min(box[1], box[3]), Math.max(box[0], box[2]), Math.max(box[1], box[3])];
  let id;
  commit(() => {
    const k = kfAt(t);
    if (k) { delete k.out; k.box = box; k.t = t; return (id = k.id); }
    P.keyframes.push({id: (id = newId()), t, box});
    return id;
  });
  st.sel = new Set([id]); st.selClip = -1;
}

function addOutAt(t) {
  t = clampT(snapFrame(t));
  if (!boxAt(t - 1e-6) && !boxAt(t)) return flash('No box is shown here, so there is nothing to end.');
  let id;
  commit(() => {
    const k = kfAt(t);
    if (k) { delete k.box; k.out = true; return (id = k.id); }
    P.keyframes.push({id: (id = newId()), t, out: true});
    return id;
  });
  st.sel = new Set([id]); st.selClip = -1;
}

function keyframeHere() {
  const cur = boxAt(st.t);
  if (!cur) return flash('No box here: draw one on the drone.');
  setBoxAt(st.t, cur.box);
}

function deleteSelection() {
  const here = kfAt(st.t);                  // the keyframe on screen wins over a single selected one elsewhere
  if (here && st.sel.size <= 1) {
    commit(() => { P.keyframes = P.keyframes.filter(x => x !== here); });
    st.sel.clear();
  } else if (st.sel.size) {
    const ids = new Set(st.sel);
    commit(() => { P.keyframes = P.keyframes.filter(k => !ids.has(k.id)); });
    st.sel.clear();
  } else if (st.selClip >= 0 && hasVideo()) {
    if (P.align.locked) return flash('Unlock the alignment (L) to change the iPhone clip.');
    const i = st.selClip;
    commit(() => { P.vclips.splice(i, 1); });
    st.selClip = -1;
  }
}

function jumpKf(dir) {
  const K = P.keyframes, eps = 0.25 / fps();
  const k = dir < 0 ? [...K].reverse().find(k => k.t < st.t - eps) : K.find(k => k.t > st.t + eps);
  if (!k) return;
  st.sel = new Set([k.id]);
  st.selClip = -1;
  seek(k.t);
}

// ------------------------------------------------------------------ undo, saving
function snapshot() { return JSON.stringify({k: P.keyframes, c: P.vclips, a: P.align.corners, l: P.align.locked}); }
function restore(s) {
  const o = JSON.parse(s);
  P.keyframes = o.k; P.vclips = o.c; P.align.corners = o.a; P.align.locked = o.l;
}
function pushUndo(before) { st.undo.push(before); if (st.undo.length > 400) st.undo.shift(); st.redo = []; }
function commit(fn) {
  const before = snapshot();
  const prefer = fn();
  normalize(prefer);
  if (snapshot() !== before) { pushUndo(before); changed(); }
}
function commitCoalesced(kind, fn) {          // a burst of wheel steps or nudges is one undo step
  const now = performance.now();
  const join = st.coalesce.kind === kind && now - st.coalesce.time < 800;
  st.coalesce = {kind, time: now};
  if (!join) return commit(fn);
  fn();
  normalize();
  changed();
}
function undo() { if (!st.undo.length) return; st.redo.push(snapshot()); restore(st.undo.pop()); st.sel.clear(); changed(); }
function redo() { if (!st.redo.length) return; st.undo.push(snapshot()); restore(st.redo.pop()); st.sel.clear(); changed(); }
function changed() { applyOverlay(); scheduleSave(); updatePanel(); requestDraw(); }

let saveTimer = null;
function scheduleSave() { st.dirty = true; setSaveState('unsaved'); clearTimeout(saveTimer); saveTimer = setTimeout(save, 600); }
async function save() {
  clearTimeout(saveTimer);
  const body = JSON.stringify({version: 1, stamp: S.stamp, raw: S.raw, video: hasVideo() ? S.video.name : null,
                               keyframes: P.keyframes, vclips: P.vclips, align: P.align, view: P.view});
  try {
    const r = await fetch('/api/project', {method: 'PUT', headers: {'Content-Type': 'application/json'}, body});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error);
    st.dirty = false;
    setSaveState('saved ' + j.saved.slice(11));
  } catch (e) { setSaveState('SAVE FAILED: ' + e.message, true); }
}
function setSaveState(text, err) { const el = $('saveState'); el.textContent = text; el.classList.toggle('err', !!err); }
window.addEventListener('beforeunload', e => { if (st.dirty) { save(); e.preventDefault(); e.returnValue = ''; } });

let flashTimer = null;
function flash(text) {
  const el = $('stageMsg');
  el.textContent = text; el.style.display = 'block'; el.dataset.flash = '1';
  clearTimeout(flashTimer);
  flashTimer = setTimeout(() => { el.dataset.flash = ''; requestDraw(); }, 2200);
}

// ------------------------------------------------------------------ events: chunks and rendering
const chunks = new Map(), pending = new Map();
let chunkBytes = 0;
function getChunk(c) {
  const ch = chunks.get(c);
  if (ch) { chunks.delete(c); chunks.set(c, ch); return ch; }
  if (c < 0 || c * CHUNK_US > S.duration_s * 1e6 + CHUNK_US || pending.has(c)) return null;
  pending.set(c, fetch(`/api/events?t0=${c * CHUNK_US}&t1=${(c + 1) * CHUNK_US}`).then(r => r.arrayBuffer()).then(buf => {
    const n = new Uint32Array(buf, 0, 1)[0];
    const ch = {t: new Uint32Array(buf, 8, n), x: new Uint16Array(buf, 8 + 4 * n, n), y: new Uint16Array(buf, 8 + 6 * n, n),
                p: new Uint8Array(buf, 8 + 8 * n, n), bytes: buf.byteLength};
    chunks.set(c, ch);
    chunkBytes += ch.bytes;
    while (chunkBytes > CACHE_BYTES && chunks.size > 6) {
      const [k, v] = chunks.entries().next().value;
      chunks.delete(k); chunkBytes -= v.bytes;
    }
    pending.delete(c);
    requestDraw();
  }).catch(() => pending.delete(c)));
  return null;
}

function renderEvents() {
  const w = S.width;
  const t1 = Math.round(st.t * 1e6), t0 = t1 - Math.round(P.view.winMs * 1000);
  const countMode = P.view.colorMode === 'count';
  px.fill(BG);
  if (countMode) counts.fill(0);
  let missing = false;
  if (t1 > 0) {
    for (let c = Math.floor(Math.max(t0, 0) / CHUNK_US); c <= Math.floor((t1 - 1) / CHUNK_US); c++) {
      const ch = getChunk(c);
      if (!ch) { missing = true; continue; }
      const a = lowerBound(ch.t, t0), b = lowerBound(ch.t, t1);
      const X = ch.x, Y = ch.y, Pp = ch.p;
      if (countMode) for (let i = a; i < b; i++) counts[Y[i] * w + X[i]]++;
      else for (let i = a; i < b; i++) px[Y[i] * w + X[i]] = Pp[i] ? ON : OFF;
    }
  }
  if (countMode) {
    for (let i = 0; i < counts.length; i++) {
      const c = counts[i];
      if (c) { const v = Math.min(255, 50 + c * 30); px[i] = 0xff000000 | (v << 16) | (v << 8) | v; }
    }
  }
  evCtx.putImageData(img, 0, 0);
  const here = Math.floor(t1 / CHUNK_US);                       // fetch ahead
  getChunk(here + 1);
  if (st.playing) { getChunk(here + 2); getChunk(here + 3); } else getChunk(here - 1);
  const msg = $('stageMsg');
  if (msg.dataset.flash === '1') return;
  const cut = inCut(st.t);
  let text = '';
  if (st.t < 0 || st.t > S.duration_s) text = 'Outside the event recording';
  else if (cut) text = `Cut stretch ${cut[0]}-${cut[1]} s: no events here`;
  else if (missing) text = 'Loading events...';
  msg.textContent = text;
  msg.style.display = text ? 'block' : 'none';
}

// ------------------------------------------------------------------ stage view and overlay
function applyView() {
  $('world').style.transform = `translate(${st.view.ox}px, ${st.view.oy}px) scale(${st.view.s})`;
}
function fitView() {
  const r = stage.getBoundingClientRect();
  const s = Math.min(r.width / S.width, r.height / S.height) * 0.97;
  Object.assign(st.view, {s, ox: (r.width - S.width * s) / 2, oy: (r.height - S.height * s) / 2, fit: true});
  applyView();
  requestDraw();
}
const toScreen = (u, v) => [st.view.ox + u * st.view.s, st.view.oy + v * st.view.s];
const toEvent = (sx, sy) => [(sx - st.view.ox) / st.view.s, (sy - st.view.oy) / st.view.s];
function stagePos(e) { const r = stage.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }

function homography(src, dst) {
  const A = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u]);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y, v]);
  }
  for (let c = 0; c < 8; c++) {
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]];
    for (let r = 0; r < 8; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      for (let k = c; k < 9; k++) A[r][k] -= f * A[c][k];
    }
  }
  return A.map((row, i) => row[8] / row[i]);
}

function defaultCorners() {
  const [vw, vh] = S.video.size;
  const w = 650, h = w * vh / vw, cx = S.width / 2, cy = S.height / 2;
  return [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]];
}

function applyOverlay() {
  if (!hasVideo()) return;
  const [vw, vh] = S.video.size;
  const h = homography([[0, 0], [vw, 0], [vw, vh], [0, vh]], P.align.corners);
  for (const el of [vid, frameImg]) {
    el.style.width = vw + 'px';
    el.style.height = vh + 'px';
    el.style.transform = `matrix3d(${h[0]},${h[3]},0,${h[6]},${h[1]},${h[4]},0,${h[7]},0,0,1,0,${h[2]},${h[5]},0,1)`;
    el.style.opacity = P.align.opacity;
    el.style.mixBlendMode = P.align.blend;
  }
}

function transformCorners(fn) { P.align.corners = P.align.corners.map(([x, y]) => fn(x, y)); }
function centroid() { const c = P.align.corners; return [c.reduce((s, p) => s + p[0], 0) / 4, c.reduce((s, p) => s + p[1], 0) / 4]; }
function scaleOverlay(f, cx, cy) { transformCorners((x, y) => [cx + (x - cx) * f, cy + (y - cy) * f]); }
function rotateOverlay(deg, cx, cy) {
  const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  transformCorners((x, y) => [cx + (x - cx) * c - (y - cy) * s, cy + (x - cx) * s + (y - cy) * c]);
}
function pointInQuad([x, y], q) {
  let inside = false;
  for (let i = 0, j = 3; i < 4; j = i++) {
    const [xi, yi] = q[i], [xj, yj] = q[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
function cornerHit(sx, sy) {
  return P.align.corners.findIndex(([u, v]) => { const [x, y] = toScreen(u, v); return Math.hypot(x - sx, y - sy) < 10; });
}

let pendingSeek = null;
function activeClip(t) {
  if (!hasVideo()) return null;
  return P.vclips.find(c => t >= c.start && t < c.start + (c.out - c.in)) || null;
}
// Playing: the <video> element. Paused: the exact frame as a JPEG from the server (frames.py) once it has it, else a
// seek of the <video>. fr.stale: the JPEG shown predates the last playback, so the paused video is nearer the truth.
const fr = {shown: -1, loading: -1, want: -1, ready: 0, ok: true, stale: false};
function setVisible(showVideo, showImg) {
  vid.style.visibility = showVideo ? 'visible' : 'hidden';
  frameImg.style.visibility = showImg ? 'visible' : 'hidden';
}
function syncVideo() {
  if (!hasVideo()) return;
  const c = activeClip(st.t);
  const vis = !!c && P.align.visible;
  if (!c) { if (!vid.paused) vid.pause(); setVisible(false, false); return; }
  const want = c.in + (st.t - c.start);
  if (st.playing) {
    if (vid.playbackRate !== st.rate) vid.playbackRate = st.rate;
    if (vid.paused) { st.videoLive = false; vid.currentTime = want; vid.play().catch(() => {}); }
    else if (Math.abs(vid.currentTime - want) > 0.15) vid.currentTime = want;
    const imgFirst = !st.videoLive && fr.shown >= 0;          // until the video really plays, keep the still
    setVisible(vis && !imgFirst, vis && imgFirst);
    return;
  }
  if (!vid.paused) vid.pause();
  const k = videoFrame(want);
  if (fr.ok && k < fr.ready) {
    requestFrame(k);
    const img = fr.shown >= 0 && !fr.stale;
    setVisible(vis && !img, vis && img);
    if (img) return;
  } else setVisible(vis, false);
  if (vid.seeking) { pendingSeek = want; return; }
  showVideoFrame(want);
}
function requestFrame(k) {
  fr.want = k;
  if (k === fr.shown && !fr.stale) return;
  if (fr.loading >= 0) return;                                 // one at a time; the latest wanted follows
  fr.loading = k;
  fetch(`/api/frame?k=${k}`).then(r => (r.ok ? r.blob() : null)).then(b => {
    fr.loading = -1;
    if (b) {
      const url = URL.createObjectURL(b), old = frameImg.src;
      frameImg.onload = () => { if (old.startsWith('blob:')) URL.revokeObjectURL(old); requestDraw(); };
      frameImg.src = url;
      fr.shown = k;
      fr.stale = false;
    } else fr.ready = Math.min(fr.ready, k);
    if (!st.playing && fr.want !== fr.shown && fr.want < fr.ready) requestFrame(fr.want);
    requestDraw();
  }).catch(() => { fr.loading = -1; fr.ok = false; requestDraw(); });
}
async function pollFrames() {
  try {
    const s = await (await fetch('/api/status')).json();
    fr.ready = s.frames_ready;
    const el = $('framesInfo');
    if (s.frames_error) { fr.ok = false; el.textContent = 'Frame cache failed (' + s.frames_error + '); stepping seeks the video.'; return; }
    el.textContent = s.frames_ready < s.frames_total
      ? `Caching phone frames for instant stepping: ${s.frames_ready.toLocaleString()} / ${s.frames_total.toLocaleString()}`
      : '';
    if (s.frames_ready < s.frames_total) setTimeout(pollFrames, 1500);
    requestDraw();
  } catch (e) { setTimeout(pollFrames, 3000); }
}
const videoFrame = t => Math.floor(t * S.video.fps + 1e-6);
function showVideoFrame(want) {               // the frame shown at time want; seek to its middle, never its edge
  const k = videoFrame(want);
  if (videoFrame(vid.currentTime) !== k) vid.currentTime = (k + 0.5) / S.video.fps;
}
vid.addEventListener('seeked', () => {
  if (pendingSeek === null) return;
  const w = pendingSeek;
  pendingSeek = null;
  showVideoFrame(w);
});

// ------------------------------------------------------------------ stage drawing
function resizeCanvas(c, ctx) {
  const d = window.devicePixelRatio || 1;
  c.width = Math.round(c.clientWidth * d);
  c.height = Math.round(c.clientHeight * d);
  ctx.setTransform(d, 0, 0, d, 0, 0);
}

function boxHandleHit(box, sx, sy) {
  const [x1, y1] = toScreen(box[0], box[1]), [x2, y2] = toScreen(box[2], box[3]);
  const near = (a, b, r) => Math.abs(a - b) < r;
  const corners = {nw: [x1, y1], ne: [x2, y1], se: [x2, y2], sw: [x1, y2]};
  for (const [k, [x, y]] of Object.entries(corners)) if (near(sx, x, 7) && near(sy, y, 7)) return k;
  const inX = sx > x1 && sx < x2, inY = sy > y1 && sy < y2;
  if (inY && near(sx, x1, 5)) return 'w';
  if (inY && near(sx, x2, 5)) return 'e';
  if (inX && near(sy, y1, 5)) return 'n';
  if (inX && near(sy, y2, 5)) return 's';
  if (inX && inY) return 'move';
  return null;
}
const HANDLE_CURSOR = {nw: 'nwse-resize', se: 'nwse-resize', ne: 'nesw-resize', sw: 'nesw-resize', n: 'ns-resize',
                       s: 'ns-resize', e: 'ew-resize', w: 'ew-resize', move: 'move'};

function strokeBox(box, color, dash, width) {
  const [x1, y1] = toScreen(box[0], box[1]), [x2, y2] = toScreen(box[2], box[3]);
  actx.setLineDash(dash || []);
  actx.strokeStyle = color;
  actx.lineWidth = width || 1.5;
  actx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  actx.setLineDash([]);
  return [x1, y1, x2, y2];
}

function drawAnn() {
  actx.clearRect(0, 0, ann.clientWidth, ann.clientHeight);
  const [sx1, sy1] = toScreen(0, 0), [sx2, sy2] = toScreen(S.width, S.height);
  actx.strokeStyle = '#444'; actx.lineWidth = 1;
  actx.strokeRect(sx1 - 0.5, sy1 - 0.5, sx2 - sx1 + 1, sy2 - sy1 + 1);

  if (aligning()) {
    const q = P.align.corners.map(([u, v]) => toScreen(u, v));
    actx.setLineDash([6, 4]); actx.strokeStyle = '#a98bff'; actx.lineWidth = 1.5;
    actx.beginPath(); q.forEach(([x, y], i) => i ? actx.lineTo(x, y) : actx.moveTo(x, y)); actx.closePath(); actx.stroke();
    actx.setLineDash([]);
    for (const [x, y] of q) { actx.fillStyle = '#a98bff'; actx.fillRect(x - 5, y - 5, 10, 10); }
  }

  const d = st.drag && ['new', 'move', 'resize'].includes(st.drag.kind) ? st.drag : null;
  const cur = boxAt(st.t);
  if (!d && cur) {
    for (const g of [cur.prev, cur.next]) if (g && !g.out && g !== cur.kf) strokeBox(g.box, 'rgba(255,212,0,0.28)', [2, 3], 1);
  }
  const box = d ? d.box : cur && cur.box;
  if (box) {
    const isKey = d || (cur && cur.kf);
    const [x1, y1, x2, y2] = strokeBox(box, '#ffd400', isKey ? [] : [5, 4], isKey ? 2 : 1.5);
    const bx = [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)];
    if (!aligning()) {
      actx.fillStyle = '#ffd400';
      for (const [x, y] of [[bx[0], bx[1]], [bx[2], bx[1]], [bx[2], bx[3]], [bx[0], bx[3]]]) actx.fillRect(x - 3, y - 3, 6, 6);
    }
    const wpx = Math.abs(box[2] - box[0]), hpx = Math.abs(box[3] - box[1]);
    const label = `${d ? 'new keyframe' : cur.kind} ${wpx.toFixed(0)}x${hpx.toFixed(0)}`;
    actx.font = '12px Segoe UI, sans-serif';
    const tw = actx.measureText(label).width;
    actx.fillStyle = 'rgba(0,0,0,.6)';
    actx.fillRect(bx[0], bx[1] - 17, tw + 8, 15);
    actx.fillStyle = '#ffd400';
    actx.fillText(label, bx[0] + 4, bx[1] - 6);
  }
}

// ------------------------------------------------------------------ stage mouse
stage.addEventListener('contextmenu', e => e.preventDefault());
stage.addEventListener('mousedown', e => {
  const [sx, sy] = stagePos(e), [u, v] = toEvent(sx, sy);
  if (st.playing) pause();
  if (e.button === 1 || e.button === 2) {
    st.drag = {kind: 'pan', sx, sy, ox: st.view.ox, oy: st.view.oy};
    e.preventDefault();
    return;
  }
  if (e.button !== 0) return;
  if (aligning()) {
    const ci = cornerHit(sx, sy);
    if (ci >= 0) st.drag = {kind: 'corner', i: ci, before: snapshot()};
    else if (pointInQuad([u, v], P.align.corners)) st.drag = {kind: 'overlay', u, v, orig: P.align.corners.map(c => c.slice()), before: snapshot()};
    else st.drag = {kind: 'pan', sx, sy, ox: st.view.ox, oy: st.view.oy};
    return;
  }
  const cur = boxAt(st.t);
  const h = cur ? boxHandleHit(cur.box, sx, sy) : null;
  if (h) st.drag = {kind: h === 'move' ? 'move' : 'resize', handle: h, u, v, sx, sy, orig: cur.box.slice(), box: cur.box.slice()};
  else st.drag = {kind: 'new', u, v, sx, sy, box: [u, v, u, v]};
  requestDraw();
});

function stageDragMove(e) {
  const d = st.drag, [sx, sy] = stagePos(e), [u, v] = toEvent(sx, sy);
  if (d.kind === 'pan') {
    st.view.ox = d.ox + sx - d.sx; st.view.oy = d.oy + sy - d.sy; st.view.fit = false; applyView();
  } else if (d.kind === 'corner') {
    P.align.corners[d.i] = [u, v]; applyOverlay();
  } else if (d.kind === 'overlay') {
    P.align.corners = d.orig.map(([x, y]) => [x + u - d.u, y + v - d.v]); applyOverlay();
  } else if (d.kind === 'new') {
    d.box = [d.u, d.v, clamp(u, -1, S.width + 1), clamp(v, -1, S.height + 1)];
  } else if (d.kind === 'move') {
    const du = u - d.u, dv = v - d.v;
    d.box = [d.orig[0] + du, d.orig[1] + dv, d.orig[2] + du, d.orig[3] + dv];
  } else if (d.kind === 'resize') {
    const du = u - d.u, dv = v - d.v, b = d.orig.slice();
    if (d.handle.includes('w')) b[0] += du;
    if (d.handle.includes('e')) b[2] += du;
    if (d.handle.includes('n')) b[1] += dv;
    if (d.handle.includes('s')) b[3] += dv;
    d.box = b;
  }
  requestDraw();
}

function stageDragEnd(e) {
  const d = st.drag;
  st.drag = null;
  if (d.kind === 'corner' || d.kind === 'overlay') {
    if (snapshot() !== d.before) { pushUndo(d.before); changed(); }
    return;
  }
  if (d.kind === 'pan') return;
  const [sx, sy] = stagePos(e);
  const movedPx = Math.hypot(sx - d.sx, sy - d.sy);
  const b = d.box, w = Math.abs(b[2] - b[0]), h = Math.abs(b[3] - b[1]);
  if (d.kind === 'new' && (movedPx < 4 || w < 1.5 || h < 1.5)) { st.sel.clear(); requestDraw(); return; }
  if (d.kind !== 'new' && movedPx < 2) { requestDraw(); return; }
  setBoxAt(st.t, b);
}

stage.addEventListener('mousemove', e => {
  const [sx, sy] = stagePos(e);
  st.mouse = toEvent(sx, sy);
  if (!st.drag) {
    let cursor = 'crosshair';
    if (aligning()) cursor = cornerHit(sx, sy) >= 0 ? 'move' : pointInQuad(st.mouse, P.align.corners) ? 'grab' : 'default';
    else { const cur = boxAt(st.t); const h = cur && boxHandleHit(cur.box, sx, sy); if (h) cursor = HANDLE_CURSOR[h]; }
    stage.style.cursor = cursor;
  }
  updateCursorInfo();
});
stage.addEventListener('mouseleave', () => { st.mouse = null; updateCursorInfo(); });

stage.addEventListener('wheel', e => {
  e.preventDefault();
  const [sx, sy] = stagePos(e), [u, v] = toEvent(sx, sy);
  const d = e.deltaY || e.deltaX;
  if (aligning() && (e.shiftKey || e.altKey)) {
    if (e.shiftKey) commitCoalesced('scale', () => scaleOverlay(Math.exp(-d * 0.0001), u, v));
    else commitCoalesced('rotate', () => rotateOverlay(-d * 0.001, u, v));
    return;
  }
  const s2 = clamp(st.view.s * Math.exp(-d * 0.0015), 0.3, 60);
  st.view.ox = sx - (sx - st.view.ox) * s2 / st.view.s;
  st.view.oy = sy - (sy - st.view.oy) * s2 / st.view.s;
  st.view.s = s2; st.view.fit = false;
  applyView();
  requestDraw();
  updateCursorInfo();
}, {passive: false});

// ------------------------------------------------------------------ timeline
const tx = t => HEADER + (t - tl.t0) * tl.pps;
const xt = x => tl.t0 + (x - HEADER) / tl.pps;
function trackBox(id) {
  let y = RULER + GAP;
  for (const tr of TRACKS) { if (tr.id === id) return [y, tr.h]; y += tr.h + GAP; }
}
function laneAt(y) {
  for (const tr of TRACKS) { const [y0, h] = trackBox(tr.id); if (y >= y0 && y < y0 + h) return tr.id; }
  return null;
}
function tlRange() {
  let a = 0, b = S.duration_s;
  if (hasVideo()) for (const c of P.vclips) { a = Math.min(a, c.start); b = Math.max(b, c.start + c.out - c.in); }
  return [a - 2, b + 2];
}
function fitTimeline() {
  const [a, b] = tlRange();
  tl.pps = (tlc.clientWidth - HEADER - 12) / (b - a);
  tl.t0 = a;
  requestDraw();
}
function zoomTimeline(f, x) {
  x = x ?? tx(st.t);
  const t = xt(x);
  tl.pps = clamp(tl.pps * f, 0.05, 3000);
  tl.t0 = t - (x - HEADER) / tl.pps;
  requestDraw();
}

function pickStep(pps) {
  const steps = [1 / 30, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
  return steps.find(s => s * pps >= 70) || 1200;
}
function tickLabel(t, step) {
  if (step < 1) return fmtT(t).replace(/0+$/, '').replace(/\.$/, '');
  const s = Math.round(Math.abs(t)), m = Math.floor(s / 60);
  return (t < 0 ? '-' : '') + m + ':' + pad(s - m * 60);
}

function drawTimeline() {
  const w = tlc.clientWidth, h = tlc.clientHeight;
  tctx.fillStyle = '#232325'; tctx.fillRect(0, 0, w, h);
  // ruler
  tctx.fillStyle = '#1c1c1e'; tctx.fillRect(HEADER, 0, w - HEADER, RULER);
  const step = pickStep(tl.pps), minor = step / 5;
  tctx.font = '11px Segoe UI, sans-serif'; tctx.textBaseline = 'middle';
  for (let i = Math.floor(xt(HEADER) / minor); i * minor < xt(w); i++) {
    const t = i * minor, x = Math.round(tx(t)) + 0.5;
    if (x < HEADER) continue;
    const major = i % 5 === 0;
    tctx.strokeStyle = major ? '#777' : '#444';
    tctx.beginPath(); tctx.moveTo(x, major ? 10 : 17); tctx.lineTo(x, RULER); tctx.stroke();
    if (major) { tctx.fillStyle = '#aaa'; tctx.fillText(tickLabel(t, step), x + 3, 8); }
  }
  // lanes
  for (const tr of TRACKS) {
    const [y, th] = trackBox(tr.id);
    tctx.fillStyle = '#2b2b2f'; tctx.fillRect(0, y, HEADER - 4, th);
    tctx.fillStyle = '#1e1e21'; tctx.fillRect(HEADER, y, w - HEADER, th);
    tctx.fillStyle = '#ddd'; tctx.font = '12px Segoe UI, sans-serif';
    tctx.fillText(tr.name, 10, y + th / 2 - (tr.id === 'phone' ? 6 : 0));
    if (tr.id === 'phone') {
      tctx.fillStyle = hasVideo() ? (P.align.locked ? '#3fb27f' : '#a98bff') : '#777';
      tctx.font = '11px Segoe UI, sans-serif';
      tctx.fillText(hasVideo() ? (P.align.locked ? 'locked' : 'unlocked: editable') : 'no video', 10, y + th / 2 + 9);
    }
  }
  tctx.save();
  tctx.beginPath(); tctx.rect(HEADER, 0, w - HEADER, h); tctx.clip();
  drawEventsLane(w);
  drawPhoneLane();
  drawLabelsLane();
  // playhead
  const px0 = Math.round(tx(st.t)) + 0.5;
  tctx.strokeStyle = '#e5484d'; tctx.lineWidth = 1.5;
  tctx.beginPath(); tctx.moveTo(px0, 0); tctx.lineTo(px0, h); tctx.stroke();
  tctx.fillStyle = '#e5484d';
  tctx.beginPath(); tctx.moveTo(px0 - 6, 0); tctx.lineTo(px0 + 6, 0); tctx.lineTo(px0, 9); tctx.closePath(); tctx.fill();
  if (st.tool === 'razor' && st.tmouseX !== null && st.tmouseX > HEADER) {
    tctx.setLineDash([4, 3]); tctx.strokeStyle = '#fff'; tctx.lineWidth = 1;
    tctx.beginPath(); tctx.moveTo(st.tmouseX + 0.5, RULER); tctx.lineTo(st.tmouseX + 0.5, h); tctx.stroke();
    tctx.setLineDash([]);
  }
  tctx.restore();
  tctx.lineWidth = 1;
}

function drawEventsLane(w) {
  const [y, h] = trackBox('events');
  const x0 = tx(0), x1 = tx(S.duration_s);
  tctx.fillStyle = '#244b57'; tctx.fillRect(x0, y + 2, x1 - x0, h - 4);
  const counts = S.rate.counts, bin = S.rate.bin_s;
  tctx.fillStyle = '#5fb3c9';
  for (let x = Math.max(HEADER, Math.floor(x0)); x < Math.min(w, x1); x++) {
    const ia = Math.max(0, Math.floor(xt(x) / bin)), ib = Math.min(counts.length - 1, Math.floor(xt(x + 1) / bin));
    let m = 0;
    for (let i = ia; i <= ib; i++) if (counts[i] > m) m = counts[i];
    if (!m) continue;
    const bh = Math.log1p(m) / rateLogMax * (h - 8);
    tctx.fillRect(x, y + h - 4 - bh, 1, bh);
  }
  for (const [a, b] of S.cuts_s) {
    const xa = tx(a), xb = tx(b);
    tctx.save();
    tctx.beginPath(); tctx.rect(xa, y + 2, xb - xa, h - 4); tctx.clip();
    tctx.fillStyle = 'rgba(10,10,10,.85)'; tctx.fillRect(xa, y + 2, xb - xa, h - 4);
    tctx.strokeStyle = '#555';
    for (let x = xa - h; x < xb; x += 7) { tctx.beginPath(); tctx.moveTo(x, y + h); tctx.lineTo(x + h, y); tctx.stroke(); }
    tctx.restore();
  }
  tctx.fillStyle = '#cfe9f0'; tctx.font = '11px Segoe UI, sans-serif';
  tctx.fillText(`${S.stamp}  ${(S.n_events / 1e6).toFixed(1)} M events`, Math.max(x0, HEADER) + 6, y + 10);
}

function drawPhoneLane() {
  if (!hasVideo()) return;
  const [y, h] = trackBox('phone');
  P.vclips.forEach((c, i) => {
    const x0 = tx(c.start), x1 = tx(c.start + c.out - c.in);
    tctx.fillStyle = i === st.selClip ? '#6c72dc' : '#474c96';
    tctx.fillRect(x0, y + 2, x1 - x0, h - 4);
    if (i === st.selClip) { tctx.strokeStyle = '#fff'; tctx.strokeRect(x0 + 0.5, y + 2.5, x1 - x0 - 1, h - 5); }
    tctx.fillStyle = '#e4e5ff'; tctx.font = '11px Segoe UI, sans-serif';
    if (x1 - x0 > 60) tctx.fillText(`${S.video.name}  ${fmtT(c.in)} - ${fmtT(c.out)}`, Math.max(x0, HEADER) + 6, y + h / 2);
  });
}

function drawLabelsLane() {
  const [y, h] = trackBox('labels');
  const runs = computeRuns();
  for (const r of runs) {
    const x0 = tx(r.start), x1 = tx(r.end);
    const sel = r.ids.every(id => st.sel.has(id));
    tctx.fillStyle = sel ? '#f4bd5d' : r.closed ? '#b57a1c' : '#8a5d17';
    tctx.fillRect(x0, y + 10, x1 - x0, h - 20);
    if (!r.closed && x1 - x0 > 120) {
      tctx.fillStyle = '#ffe3b0'; tctx.font = '11px Segoe UI, sans-serif';
      tctx.fillText('holds to the end: press X where the drone leaves', Math.max(x0, HEADER) + 8, y + h / 2);
    }
  }
  const cy = y + h / 2;
  for (const k of P.keyframes) {
    const x = tx(k.t);
    const sel = st.sel.has(k.id);
    if (k.out) {
      tctx.fillStyle = sel ? '#5fd3ff' : '#e5484d';
      tctx.fillRect(x - 1.5, y + 4, 3, h - 8);
      tctx.beginPath(); tctx.moveTo(x, y + 4); tctx.lineTo(x + 7, y + 8); tctx.lineTo(x, y + 12); tctx.closePath(); tctx.fill();
    } else {
      tctx.fillStyle = sel ? '#5fd3ff' : '#ffd84d';
      tctx.strokeStyle = '#2a1d00';
      tctx.beginPath(); tctx.moveTo(x, cy - 7); tctx.lineTo(x + 6, cy); tctx.lineTo(x, cy + 7); tctx.lineTo(x - 6, cy); tctx.closePath();
      tctx.fill(); tctx.stroke();
    }
  }
  if (!P.keyframes.length) {
    tctx.fillStyle = '#777'; tctx.font = '12px Segoe UI, sans-serif';
    tctx.fillText(P.align.locked || !hasVideo() ? 'Draw a box around the drone to add the first keyframe'
                                                : 'Align and lock the iPhone video first (L), then draw boxes', HEADER + 10, cy);
  }
}

function kfHit(x) {
  let best = null, bd = 7;
  for (const k of P.keyframes) { const d = Math.abs(tx(k.t) - x); if (d < bd) { bd = d; best = k; } }
  return best;
}
function runHit(x) { return computeRuns().find(r => x >= tx(r.start) && x <= tx(r.end)) || null; }
function clipHit(x) {
  for (let i = P.vclips.length - 1; i >= 0; i--) {
    const c = P.vclips[i], x0 = tx(c.start), x1 = tx(c.start + c.out - c.in);
    if (x < x0 - 4 || x > x1 + 4) continue;
    if (Math.abs(x - x0) < 6) return {i, part: 'left'};
    if (Math.abs(x - x1) < 6) return {i, part: 'right'};
    return {i, part: 'body'};
  }
  return null;
}
function tlPos(e) { const r = tlc.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; }
function snapToPlayhead(x) { return Math.abs(x - tx(st.t)) < 7 ? st.t : snapFrame(xt(x)); }

tlc.addEventListener('contextmenu', e => e.preventDefault());
tlc.addEventListener('mousedown', e => {
  const [x, y] = tlPos(e);
  if (st.playing) pause();
  if (e.button === 1 || e.button === 2) { st.tdrag = {kind: 'pan', x, t0: tl.t0}; e.preventDefault(); return; }
  if (e.button !== 0 || x < HEADER) return;
  if (y < RULER + 2) { st.tdrag = {kind: 'scrub'}; seek(xt(x)); return; }
  const lane = laneAt(y);
  if (st.tool === 'razor') { razorAt(lane, snapToPlayhead(x)); return; }
  if (lane === 'labels') {
    const k = kfHit(x);
    const run = k ? null : runHit(x);
    if (k || run) {
      if (k && e.shiftKey) { st.sel.has(k.id) ? st.sel.delete(k.id) : st.sel.add(k.id); }
      else if (k && !st.sel.has(k.id)) st.sel = new Set([k.id]);
      else if (run) st.sel = new Set(run.ids);
      st.selClip = -1;
      const anchor = k || P.keyframes.find(q => q.id === run.ids[0]);
      if (k) seek(k.t);
      st.tdrag = {kind: 'kf', anchor: anchor.id, x0: x, moved: false, before: snapshot(),
                  orig: new Map(P.keyframes.filter(q => st.sel.has(q.id)).map(q => [q.id, q.t]))};
      requestDraw(); updatePanel();
      return;
    }
  }
  if (lane === 'phone' && hasVideo()) {
    const hit = clipHit(x);
    if (hit) {
      st.selClip = hit.i; st.sel.clear();
      if (!P.align.locked) st.tdrag = {kind: 'clip', ...hit, x0: x, orig: {...P.vclips[hit.i]}, before: snapshot(), moved: false};
      else flash('The iPhone clip is locked with the alignment: unlock (L) to move it.');
      requestDraw(); updatePanel();
      return;
    }
  }
  st.sel.clear(); st.selClip = -1;
  st.tdrag = {kind: 'scrub'};
  seek(xt(x));
  updatePanel();
});

function timelineDragMove(e) {
  const d = st.tdrag, [x] = tlPos(e);
  if (d.kind === 'pan') { tl.t0 = d.t0 - (x - d.x) / tl.pps; requestDraw(); return; }
  if (d.kind === 'scrub') { seek(xt(x)); return; }
  if (!d.moved && Math.abs(x - d.x0) < 3) return;
  if (d.kind === 'kf' && !d.orig.has(d.anchor)) return;           // shift-click took it out of the selection
  d.moved = true;
  const dt = (x - d.x0) / tl.pps;
  if (d.kind === 'kf') {
    const a0 = d.orig.get(d.anchor);
    const shift = clampT(snapFrame(a0 + dt)) - a0;
    for (const k of P.keyframes) if (d.orig.has(k.id)) k.t = clampT(d.orig.get(k.id) + shift);
    P.keyframes.sort((a, b) => a.t - b.t);
  } else if (d.kind === 'clip') {
    const c = P.vclips[d.i], o = d.orig;
    if (d.part === 'body') c.start = o.start + dt;
    else if (d.part === 'left') { const nin = clamp(o.in + dt, 0, o.out - 0.2); c.start = o.start + nin - o.in; c.in = nin; }
    else c.out = clamp(o.out + dt, o.in + 0.2, S.video.duration_s);
    updatePanel();
  }
  requestDraw();
}
function timelineDragEnd() {
  const d = st.tdrag;
  st.tdrag = null;
  if ((d.kind === 'kf' || d.kind === 'clip') && d.moved) {
    normalize(d.anchor);
    if (snapshot() !== d.before) { pushUndo(d.before); changed(); }
  }
}

function razorAt(lane, t) {
  if (lane === 'phone' && hasVideo()) {
    if (P.align.locked) return flash('Unlock the alignment (L) to cut the iPhone clip.');
    const i = P.vclips.findIndex(c => t > c.start + 0.05 && t < c.start + c.out - c.in - 0.05);
    if (i < 0) return;
    commit(() => {
      const c = P.vclips[i], cut = c.in + (t - c.start);
      P.vclips.splice(i, 1, {start: c.start, in: c.in, out: cut}, {start: t, in: cut, out: c.out});
    });
  } else if (lane === 'labels') addOutAt(t);
}

tlc.addEventListener('mousemove', e => {
  const [x, y] = tlPos(e);
  st.tmouseX = x;
  if (!st.tdrag) {
    const lane = laneAt(y);
    let cursor = 'default';
    if (st.tool === 'razor' && x > HEADER) cursor = 'crosshair';
    else if (y < RULER + 2 && x > HEADER) cursor = 'col-resize';
    else if (lane === 'labels' && (kfHit(x) || runHit(x))) cursor = 'pointer';
    else if (lane === 'phone' && hasVideo()) {
      const hit = clipHit(x);
      if (hit) cursor = P.align.locked ? 'not-allowed' : hit.part === 'body' ? 'grab' : 'ew-resize';
    }
    tlc.style.cursor = cursor;
    if (st.tool === 'razor') requestDraw();
  }
});
tlc.addEventListener('mouseleave', () => { st.tmouseX = null; requestDraw(); });
tlc.addEventListener('wheel', e => {
  e.preventDefault();
  const [x] = tlPos(e);
  if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) { tl.t0 += (e.deltaX || e.deltaY) / tl.pps; requestDraw(); }
  else zoomTimeline(Math.exp(-e.deltaY * 0.0015), Math.max(x, HEADER));
}, {passive: false});

window.addEventListener('mousemove', e => {
  if (st.drag) stageDragMove(e);
  if (st.tdrag) timelineDragMove(e);
});
window.addEventListener('mouseup', e => {
  if (st.drag) stageDragEnd(e);
  if (st.tdrag) timelineDragEnd(e);
});

// ------------------------------------------------------------------ transport
function seek(t) {
  const [a, b] = tlRange();
  st.t = snapFrame(clamp(t, a, b));
  localStorage.setItem('labeller.t.' + S.stamp, st.t);
  requestDraw();
}
function step(n) { if (st.playing) pause(); seek(st.t + n / fps()); }
function play() {
  if (st.t >= tlRange()[1] - 0.05) seek(0);
  st.playing = true; st.lastNow = performance.now();
  st.videoLive = false;
  fr.stale = true;
  $('play').innerHTML = '&#10074;&#10074;';
  requestDraw();
}
function pause() {
  const c = st.playing && activeClip(st.t);
  if (c && !vid.paused && vid.currentTime > c.in) st.t = c.start + vid.currentTime - c.in;   // stop where the video is
  st.playing = false;
  $('play').innerHTML = '&#9654;';
  if (hasVideo()) vid.pause();
  seek(st.t);
  syncVideo();
}
const togglePlay = () => (st.playing ? pause() : play());

let drawQueued = false;
function requestDraw() { if (!drawQueued) { drawQueued = true; requestAnimationFrame(frame); } }
function frame(now) {
  drawQueued = false;
  if (st.playing) {
    const c = activeClip(st.t);                       // the playing video is the clock; the wall clock elsewhere
    if (c && !vid.paused && !vid.seeking && vid.readyState >= 2 && vid.currentTime > c.in) st.t = c.start + vid.currentTime - c.in;
    else st.t += (now - st.lastNow) / 1000 * st.rate;
    st.lastNow = now;
    const end = tlRange()[1];
    if (st.t >= end) { st.t = end; pause(); }
    else requestDraw();
    const x = tx(st.t), w = tlc.clientWidth;           // keep the playhead in view
    if (x > w - 30 || x < HEADER) tl.t0 = st.t - 20 / tl.pps;
  }
  renderEvents();
  syncVideo();
  drawAnn();
  drawTimeline();
  updateClock();
}

// ------------------------------------------------------------------ panel
function updateClock() {
  $('clock').innerHTML = `<b>${fmtT(st.t)}</b> &nbsp;${clockStr(st.t)} &nbsp;frame ${Math.round(st.t * fps())}`;
  const cur = boxAt(st.t);
  $('boxInfo').innerHTML = cur
    ? `${cur.kind}<br>${cur.box.map(v => v.toFixed(1)).join(', ')} &nbsp;(${(cur.box[2] - cur.box[0]).toFixed(1)} x ${(cur.box[3] - cur.box[1]).toFixed(1)} px)`
    : 'no box here';
}
function updateCursorInfo() {
  const m = st.mouse;
  $('cursorInfo').textContent = (m ? `x ${m[0].toFixed(1)}  y ${m[1].toFixed(1)}   ` : '') + `zoom ${st.view.s.toFixed(2)}x`;
}

function updatePanel() {
  const locked = !aligning();
  const mode = $('mode');
  mode.textContent = locked ? 'LABEL' : 'ALIGN';
  mode.className = 'badge ' + (locked ? 'label' : 'align');
  if (hasVideo()) {
    const lb = $('lockBtn');
    lb.textContent = P.align.locked ? 'Locked: unlock to realign (L)' : 'Lock alignment and start labelling (L)';
    lb.classList.toggle('locked', P.align.locked);
    $('opacity').value = Math.round(P.align.opacity * 100);
    $('opacityVal').textContent = Math.round(P.align.opacity * 100) + '%';
    $('blend').value = P.align.blend;
    $('visible').checked = P.align.visible;
    for (const b of document.querySelectorAll('#alignBtns button, #nudgeBtns button, #clockSync')) b.disabled = P.align.locked;
    const c = P.align.corners, [vw] = S.video.size;
    const top = Math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1]);
    const ang = Math.atan2(c[1][1] - c[0][1], c[1][0] - c[0][0]) * 180 / Math.PI;
    $('alignInfo').textContent = `video width ${top.toFixed(1)} event px (${(top / vw).toFixed(4)} per video px), rotation ${ang.toFixed(2)} deg`;
    const clip = P.vclips[st.selClip] || P.vclips[0];
    $('offsetVal').textContent = clip ? `iPhone 0:00 at t = ${(clip.start - clip.in).toFixed(3)} s` : 'no clip';
    const g = S.video.offset_guess_s;
    $('clockInfo').textContent = g === null ? 'The video has no clock time.'
      : `Phone clock: video starts ${S.video.creation_time.slice(11, 19)}, events ${S.clock_start.slice(11, 19)}, so ${g.toFixed(1)} s.` +
        (P.vclips.length > 1 ? ' Nudges move the selected piece, or all pieces if none is selected.' : '');
  }
  const runs = computeRuns();
  const nBox = P.keyframes.filter(k => !k.out).length, nOut = P.keyframes.length - nBox;
  const cutIn = (a, b) => S.cuts_s.reduce((s, [c, d]) => s + Math.max(0, Math.min(b, d) - Math.max(a, c)), 0);
  const secs = runs.reduce((s, r) => s + r.end - r.start - cutIn(r.start, r.end), 0);
  $('labelStats').textContent = `${nBox} box keyframes, ${nOut} "gone" marks, ${runs.length} stretches, ${secs.toFixed(1)} s with a box`;
  const open = runs.find(r => !r.closed);
  $('labelWarn').textContent = open ? `The box from ${fmtT(open.start)} holds to the end of the recording. Press X where the drone leaves.` : '';
  $('toolSelect').classList.toggle('on', st.tool === 'select');
  $('toolRazor').classList.toggle('on', st.tool === 'razor');
}

function setTool(t) { st.tool = t; updatePanel(); requestDraw(); }
function toggleLock() {
  if (!hasVideo()) return;
  commit(() => { P.align.locked = !P.align.locked; });
  st.selClip = -1;
  updatePanel();
}
function setOpacity(v) { P.align.opacity = clamp(v, 0, 1); applyOverlay(); scheduleSave(); updatePanel(); }
function nudgeClips(d) {
  if (!hasVideo() || P.align.locked) return;
  commitCoalesced('nudge', () => {
    for (const [i, c] of P.vclips.entries()) if (st.selClip < 0 || i === st.selClip) c.start = roundUs(c.start + d);
  });
}
function clockSync() {
  if (!hasVideo() || P.align.locked || S.video.offset_guess_s === null || !P.vclips.length) return;
  const c0 = P.vclips[0], shift = S.video.offset_guess_s - (c0.start - c0.in);
  commit(() => { for (const c of P.vclips) c.start = roundUs(c.start + shift); });
}

async function doExport() {
  const out = $('exportOut');
  if (st.dirty) await save();
  out.classList.remove('err');
  out.textContent = 'exporting...';
  try {
    const r = await fetch('/api/export', {method: 'POST', headers: {'Content-Type': 'application/json'},
                                           body: JSON.stringify({class_name: P.view.className})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error);
    out.textContent = `${j.rows} rows (${j.labelled_s} s at ${j.rate_hz} Hz) from ${j.box_keyframes} keyframes in ${j.runs} stretches` +
      (j.box_px.median_w ? `, median box ${j.box_px.median_w.toFixed(1)} x ${j.box_px.median_h.toFixed(1)} px` : '') +
      `\nsequence ${j.sequence}\n` + j.files.join('\n');
  } catch (e) { out.classList.add('err'); out.textContent = 'Export failed: ' + e.message; }
}

function bindUI() {
  $('toolSelect').onclick = () => setTool('select');
  $('toolRazor').onclick = () => setTool('razor');
  $('play').onclick = togglePlay;
  $('prevFrame').onclick = () => step(-1);
  $('nextFrame').onclick = () => step(1);
  $('prevKf').onclick = () => jumpKf(-1);
  $('nextKf').onclick = () => jumpKf(1);
  $('speed').onchange = e => { st.rate = +e.target.value; if (st.playing) vid.playbackRate = st.rate; };
  $('lockBtn').onclick = toggleLock;
  $('opacity').oninput = e => setOpacity(e.target.value / 100);
  $('blend').onchange = e => { P.align.blend = e.target.value; applyOverlay(); scheduleSave(); };
  $('visible').onchange = e => { P.align.visible = e.target.checked; scheduleSave(); requestDraw(); };
  for (const b of document.querySelectorAll('#alignBtns [data-scale]'))
    b.onclick = () => commitCoalesced('scale', () => scaleOverlay(+b.dataset.scale, ...centroid()));
  for (const b of document.querySelectorAll('#alignBtns [data-rot]'))
    b.onclick = () => commitCoalesced('rotate', () => rotateOverlay(+b.dataset.rot, ...centroid()));
  $('resetAlign').onclick = () => commit(() => { P.align.corners = defaultCorners(); });
  for (const b of document.querySelectorAll('#nudgeBtns [data-nudge]')) b.onclick = () => nudgeClips(+b.dataset.nudge);
  $('clockSync').onclick = clockSync;
  $('winMs').oninput = e => { P.view.winMs = +e.target.value; $('winMsVal').textContent = P.view.winMs + ' ms'; scheduleSave(); requestDraw(); };
  $('colorMode').onchange = e => { P.view.colorMode = e.target.value; scheduleSave(); requestDraw(); };
  $('fps').onchange = e => { P.view.fps = +e.target.value; scheduleSave(); seek(st.t); };
  $('fitView').onclick = fitView;
  $('kfHere').onclick = keyframeHere;
  $('goneHere').onclick = () => addOutAt(st.t);
  $('delKf').onclick = deleteSelection;
  $('className').onchange = e => { P.view.className = e.target.value.trim() || S.class_name; scheduleSave(); };
  $('exportBtn').onclick = doExport;
  document.addEventListener('click', e => { if (e.target.tagName === 'BUTTON') e.target.blur(); });

  window.addEventListener('keydown', e => {
    const tag = e.target.tagName;
    if (tag === 'INPUT' && (e.target.type === 'text' || e.target.type === 'number')) {
      if (e.key === 'Enter' || e.key === 'Escape') e.target.blur();
      return;
    }
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'BUTTON') e.target.blur();
    const k = e.key, ctrl = e.ctrlKey || e.metaKey;
    if (ctrl) {
      if (k === 'z' || k === 'Z') e.shiftKey ? redo() : undo();
      else if (k === 'y') redo();
      else if (k === 'k' || k === 'K') addOutAt(st.t);
      else if (k === 's') save();
      else return;
      e.preventDefault();
      return;
    }
    const big = e.shiftKey ? fps() : 1;
    switch (k) {
      case ' ': togglePlay(); break;
      case 'ArrowLeft': if (e.altKey && aligning()) commitCoalesced('nudgeXY', () => transformCorners((x, y) => [x - 1, y])); else step(-big); break;
      case 'ArrowRight': if (e.altKey && aligning()) commitCoalesced('nudgeXY', () => transformCorners((x, y) => [x + 1, y])); else step(big); break;
      case 'ArrowUp': if (e.altKey && aligning()) commitCoalesced('nudgeXY', () => transformCorners((x, y) => [x, y - 1])); else jumpKf(-1); break;
      case 'ArrowDown': if (e.altKey && aligning()) commitCoalesced('nudgeXY', () => transformCorners((x, y) => [x, y + 1])); else jumpKf(1); break;
      case 'Home': seek(0); break;
      case 'End': seek(S.duration_s); break;
      case 'k': case 'K': keyframeHere(); break;
      case 'x': case 'X': addOutAt(st.t); break;
      case 'Delete': case 'Backspace': deleteSelection(); break;
      case 'v': case 'V': setTool('select'); break;
      case 'c': case 'C': setTool('razor'); break;
      case 'l': case 'L': toggleLock(); break;
      case 'o': case 'O': P.align.visible = !P.align.visible; scheduleSave(); updatePanel(); requestDraw(); break;
      case '[': setOpacity(P.align.opacity - 0.1); break;
      case ']': setOpacity(P.align.opacity + 0.1); break;
      case 'f': case 'F': fitView(); break;
      case '\\': fitTimeline(); break;
      case '=': case '+': zoomTimeline(1.6); break;
      case '-': case '_': zoomTimeline(1 / 1.6); break;
      case 'Escape': st.sel.clear(); st.selClip = -1; st.drag = null; updatePanel(); requestDraw(); break;
      default: return;
    }
    e.preventDefault();
  });

  new ResizeObserver(() => { resizeCanvas(ann, actx); if (st.view.fit) fitView(); requestDraw(); }).observe(stage);
  new ResizeObserver(() => { resizeCanvas(tlc, tctx); requestDraw(); }).observe(tlc);
}

// ------------------------------------------------------------------ start
function defaultProject() {
  return {
    keyframes: [],
    vclips: hasVideo() ? [{start: S.video.offset_guess_s ?? 0, in: 0, out: S.video.duration_s}] : [],
    align: {corners: hasVideo() ? defaultCorners() : [], locked: !hasVideo(), opacity: 0.5, blend: 'normal', visible: true},
    view: {},
  };
}

async function init() {
  S = await (await fetch('/api/session')).json();
  const d = defaultProject();
  P = S.project ? {...d, ...S.project} : d;
  P.align = {...d.align, ...P.align};
  if (S.project && S.project.video !== (hasVideo() ? S.video.name : null)) {   // another video: its own clip and fit
    P.vclips = d.vclips;
    P.align = d.align;
  }
  P.view = {fps: 30, winMs: 33, colorMode: 'polarity', className: S.class_name, ...P.view};
  P.keyframes = P.keyframes.map((k, i) => ({...k, id: i + 1}));    // ids only matter within a page load
  normalize();
  $('title').textContent = `${S.raw}` + (hasVideo() ? ` + ${S.video.name}` : '');
  evCanvas.width = S.width; evCanvas.height = S.height;
  for (const el of [$('world'), evCanvas]) { el.style.width = S.width + 'px'; el.style.height = S.height + 'px'; }
  img = evCtx.createImageData(S.width, S.height);
  px = new Uint32Array(img.data.buffer);
  counts = new Uint16Array(S.width * S.height);
  rateLogMax = Math.log1p(Math.max(1, ...S.rate.counts));
  if (hasVideo()) {
    vid.src = S.video.url;
    vid.addEventListener('loadeddata', requestDraw);
    vid.addEventListener('seeked', requestDraw);
    vid.addEventListener('playing', () => { st.videoLive = true; requestDraw(); });
    applyOverlay();
    pollFrames();
  } else {
    $('overlaySec').style.display = 'none';
    $('syncSec').style.display = 'none';
  }
  $('winMs').value = P.view.winMs; $('winMsVal').textContent = P.view.winMs + ' ms';
  $('colorMode').value = P.view.colorMode;
  $('fps').value = String(P.view.fps);
  $('className').value = P.view.className;
  bindUI();
  resizeCanvas(ann, actx);
  resizeCanvas(tlc, tctx);
  fitView();
  fitTimeline();
  const saved = parseFloat(localStorage.getItem('labeller.t.' + S.stamp));
  seek(Number.isFinite(saved) ? saved : 0);
  setSaveState(S.project ? 'saved ' + (S.project.saved || '').slice(11) : 'new: nothing saved yet');
  updatePanel();
  updateCursorInfo();
}

init().catch(e => { document.body.innerHTML = `<pre style="color:#f88;padding:20px">Could not start: ${e.stack || e}</pre>`; });

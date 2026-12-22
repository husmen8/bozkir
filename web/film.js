// The 90-second demo (?demo): both worlds played from a fixed plan. The plan
// is camera keys (as Blender's: a value per channel at a time, smooth in
// between, a repeated value a hold) and actions at times: captions, cards,
// settings, drawings over the world (film-marks.js).
//
// Anything that rebuilds the world (the rule, a new tileset) happens while
// the camera holds or behind a card, where a stall cannot be seen. The clock
// stops while the second world loads and never steps more than 50 ms, so a
// slow frame delays the film instead of making it jump.
//
// ?demo plays it on its own; ?demo&rec waits on the title card for Space,
// for starting a screen recording first (F11 for full screen). Esc stops it.
// &slow=N plays it N times slower. ?demo&frames=60 renders it instead:
// nothing moves until scripts/record_demo.mjs asks for the next frame, and
// that waits for the frame to be drawn and sorted, so the video is smooth on
// any GPU.

import { createMarks } from './film-marks.js';

/** Monotone cubic through (ts, vs) at t (Fritsch-Carlson): no overshoot,
 *  eased at the first and last key, and a repeated value holds still. */
export function monotone(ts, vs, t) {
  const n = ts.length;
  if (n === 1 || t <= ts[0]) return vs[0];
  if (t >= ts[n - 1]) return vs[n - 1];
  const d = [];
  for (let i = 0; i < n - 1; i++) d.push((vs[i + 1] - vs[i]) / (ts[i + 1] - ts[i]));
  const m = new Array(n).fill(0);
  for (let i = 1; i < n - 1; i++) m[i] = d[i - 1] * d[i] <= 0 ? 0 : (d[i - 1] + d[i]) / 2;
  for (let i = 0; i < n - 1; i++) {
    if (d[i] === 0) { m[i] = 0; m[i + 1] = 0; continue; }
    const a = m[i] / d[i], b = m[i + 1] / d[i], s = a * a + b * b;
    if (s > 9) { const k = 3 / Math.sqrt(s); m[i] = k * a * d[i]; m[i + 1] = k * b * d[i]; }
  }
  let k = 0;
  while (t > ts[k + 1]) k++;
  const h = ts[k + 1] - ts[k], u = (t - ts[k]) / h, u2 = u * u, u3 = u2 * u;
  return (2 * u3 - 3 * u2 + 1) * vs[k] + (u3 - 2 * u2 + u) * h * m[k]
       + (-2 * u3 + 3 * u2) * vs[k + 1] + (u3 - u2) * h * m[k + 1];
}

// Camera keys: t in seconds, angles in degrees, distance in tiles, looking
// at an anchor ('tile' the first captured tile, 'water', 'water2' a water
// spot further along the river, 'mid' halfway between tile and water,
// 'centre', or [x, y] in tiles from the centre). The rise is the growing
// world: radius and band in tiles around the first tile; past its last key
// it is off.
export const SHOTS = [
  // Stones close up, from points to ground, then the river they lie by.
  { world: 'river', preset: 'river', set: { merging: false, ranges: 0.5, mist: 0, fog: 0.35, gain: 0.2, farfield: false },
    from: 0, to: 8,
    cam: [
      { t: 0, az: 205, el: 62, d: 1.0, at: 'tile' },
      { t: 3.8, az: 220, el: 46, d: 1.15, at: 'tile' },
      { t: 8, az: 236, el: 12, d: 4.6, at: 'water' },
    ] },
  { world: 'river', preset: 'river',
    set: { classrule: false, farfield: true, merging: false, ranges: 0.5, mist: 0, fog: 0.35, gain: 0.2 },
    from: 8, to: 45,
    cam: [
      // Under the drone's photos, then down to one tile.
      { t: 8, az: 14, el: 40, d: 7.2, at: 'tile' },
      { t: 11, az: 18, el: 40, d: 7.2, at: 'tile' },
      { t: 15.4, az: 44, el: 36, d: 6.6, at: 'tile' },
      { t: 17.6, az: 60, el: 42, d: 2.7, at: 'tile' },
      { t: 22.4, az: 68, el: 44, d: 2.7, at: 'tile' },
      { t: 26.4, az: 88, el: 46, d: 7, at: 'tile' },
      { t: 31, az: 112, el: 40, d: 12, at: 'mid' },
      { t: 33, az: 116, el: 40, d: 12.5, at: 'mid' },
      { t: 40.6, az: 122, el: 40, d: 12.5, at: 'mid' },
      { t: 45, az: 146, el: 27, d: 8, at: 'mid' },
    ],
    // Out past the world to the distant land, which arrives with it.
    rise: [
      { t: 8, r: 0.9, band: 0.8 },
      { t: 22.6, r: 0.9, band: 0.8 },
      { t: 24, r: 2.2, band: 1.2 },
      { t: 30, r: 40, band: 3 },
      { t: 31.4, r: 110, band: 6 },
    ] },
  // The same tiles on other land: one shot per seed, laid out from the middle.
  ...[[11, 45, 48.4], [14, 48.4, 51.2], [57, 51.2, 54], [44, 54, 60.4]].map(([seed, from, to], i) => ({
    world: 'river', preset: 'river', terrain: { gen: 'valley', seed, size: 256 },
    set: { merging: false, ranges: 0, mist: 0, fog: 0.25, gain: 1 },
    from, to, riseAt: 'centre',
    cam: [
      { t: from, az: 118 + 9 * i, el: 47, d: 22.5, at: 'centre' },
      { t: to, az: 127 + 9 * i + (i === 3 ? 10 : 0), el: 46, d: 22, at: 'centre' },
    ],
    rise: [
      { t: from, r: 1, band: 3 },
      { t: from + 1.5, r: 24, band: 4 },
    ],
  })),
  // The second capture by the same steps, as far off as it holds.
  { world: 'desert', preset: 'readme',
    set: { classrule: false, merging: false, seahaze: 0, ranges: 0.25, mist: 0, fog: 0.35, gain: 0.2 },
    from: 60.4, to: 78,
    cam: [
      { t: 60.4, az: 10, el: 44, d: 3.1, at: 'tile' },
      { t: 65, az: 18, el: 44, d: 3.1, at: 'tile' },
      { t: 69, az: 34, el: 34, d: 13, at: 'centre' },
      { t: 74.6, az: 42, el: 33, d: 13, at: 'centre' },
      { t: 78, az: 54, el: 30, d: 12, at: 'centre' },
    ],
    rise: [
      { t: 60.4, r: 0.9, band: 0.8 },
      { t: 65, r: 0.9, band: 0.8 },
      { t: 68, r: 40, band: 3 },
      { t: 69, r: 110, band: 6 },
    ] },
  // At a walker's height along the bank, then up and away.
  { world: 'river', preset: 'river', set: { merging: false, seahaze: 0, ranges: 0.5, mist: 0, fog: 0.35, gain: 1 },
    from: 78, to: 92,
    cam: [
      { t: 78, az: 240, el: 21, d: 3.6, at: 'water2' },
      { t: 84, az: 214, el: 19, d: 3.6, at: 'water2' },
      { t: 87.6, az: 200, el: 12, d: 4.4, at: 'water' },
      { t: 92, az: 184, el: 24, d: 11, at: 'water' },
    ] },
];

// The dark is where the world changes: the next one loads behind it.
export const CARDS = {
  title: { big: 'bozkır', line: 'Worlds grown from a few square metres of real ground.' },
  dark: { big: '' },
};

// Actions. set: controls by id, as a preset would set them; tween: a slider
// (or a list of them) moved over s seconds;
// mark: drawings over the world by name with their options (film-marks.js),
// unmark: names to fade out; panel: the viewer's own panel out (true) or in;
// see: a control brought into view and lit up; chap: the part of the film,
// top left; cap: the line below; card: a card over everything.
export const EVENTS = [
  { t: 0, card: null },
  { t: 0.5, cap: 'Stones from a real riverbank, stored as soft coloured points.' },
  { t: 1.2, tween: { id: 'gain', to: 1, s: 2.4 } },
  { t: 3.7, set: { farfield: true } },
  { t: 4.0, cap: 'Together they are ground you can move through.' },
  { t: 7.0, cap: null },
  { t: 7.3, card: 'dark' },

  { t: 8.1, card: null, chap: '<i>1</i>Capture', mark: { flight: {} } },
  { t: 8.9, cap: 'Drone photos of a gravel bar on the Lütschine, Switzerland.' },
  { t: 12.4, cap: 'Where each photo was taken, and the first 3D points.' },
  { t: 15.8, unmark: ['flight'], cap: null },
  { t: 16.2, tween: { id: 'gain', to: 1, s: 1.6 } },
  { t: 17.9, mark: { piece: { links: [
    { img: 'gravel-2', label: 'gravel, Switzerland', at: [-0.45, -0.3], side: 'right' },
    { img: 'grass-1', label: 'grass, Uruguay', at: [0.66, 0.66], side: 'left' }] } } },
  { t: 18.4, cap: 'Two captures, trained into Gaussians and cut into tiles.' },
  { t: 22.2, unmark: ['piece'], cap: null },

  { t: 22.7, chap: '<i>2</i>Tiles', set: { tints: true }, mark: { set: {} } },
  { t: 23.4, cap: 'Edges of one colour always fit, so any order works.' },
  { t: 28.6, cap: null },
  { t: 29.2, set: { tints: false }, unmark: ['set'] },

  { t: 31.2, chap: '<i>3</i>Placement', cap: 'Any order works, but at random it makes no sense.' },
  { t: 33.8, cap: null, set: { classrule: true, classview: true } },
  { t: 34.2, mark: { outputs: {} } },
  { t: 36.4, cap: 'So the river decides: gravel low and near, grass elsewhere.' },
  { t: 40.4, unmark: ['outputs'] },
  { t: 40.9, set: { classview: false } },
  { t: 43.4, cap: null },

  { t: 45.0, chap: '<i>4</i>New worlds: seed 11', panel: true, see: 'genstatus' },
  { t: 45.6, cap: 'The same tiles on new land. Only the seed changes.' },
  { t: 48.4, chap: '<i>4</i>New worlds: seed 14', see: 'genstatus' },
  { t: 51.2, chap: '<i>4</i>New worlds: seed 57', see: 'genstatus' },
  { t: 54, chap: '<i>4</i>New worlds: seed 44', see: 'genstatus' },
  { t: 55.9, cap: 'Or one setting: a wider river, and its banks follow.', see: 'riverwidth' },
  ...[7, 8, 9, 10, 11, 12].map((w, i) => ({ t: 56.6 + 0.35 * i, set: { riverwidth: w } })),
  { t: 59.4, cap: null },
  { t: 59.7, card: 'dark' },

  { t: 60.5, panel: false, card: null, chap: '<i>5</i>Another capture' },
  { t: 60.9, tween: { id: 'gain', to: 1, s: 1.4 } },
  { t: 62.0, mark: { piece: { links: [{ img: 'dunes-1', label: 'dunes, California', at: [0, 0], side: 'left' }] } } },
  { t: 62.3, cap: 'The same steps on another place.' },
  { t: 65.0, unmark: ['piece'], cap: null },
  { t: 69.0, set: { classrule: true, classview: true } },
  { t: 69.3, mark: { outputs: {} } },
  { t: 74.4, unmark: ['outputs'] },
  { t: 74.8, set: { classview: false }, cap: 'Scrub in the low ground, pale sand on the heights.' },
  { t: 77.0, cap: null },
  { t: 77.3, card: 'dark' },

  { t: 78.1, card: null, chap: '<i>6</i>As game ground' },
  { t: 78.8, cap: 'The ground you see is also the ground you walk on.', mark: { mesh: {} } },
  { t: 83.4, unmark: ['mesh'], cap: null },
  { t: 85.4, chap: null },
  { t: 86.6, cap: 'Real captures, laid out by rules, live in a web browser.' },
  { t: 90.4, cap: null },
  { t: 91.2, card: 'dark' },
];

export const END = SHOTS[SHOTS.length - 1].to;


// Camera path: sample step (s) and the eye's least height over the ground
// (tiles).
const PATH_DT = 0.05, CLEAR = 0.3;

/** Gaussian smoothing of a series, sigma in samples, ends held. */
export function smooth(v, sigma) {
  const r = Math.ceil(3 * sigma), w = [];
  for (let k = -r; k <= r; k++) w.push(Math.exp(-0.5 * (k / sigma) ** 2));
  return v.map((_, i) => {
    let a = 0, b = 0;
    for (let k = -r; k <= r; k++) {
      const j = Math.min(v.length - 1, Math.max(0, i + k));
      a += w[k + r] * v[j]; b += w[k + r];
    }
    return a / b;
  });
}

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

/** The player. `api` is the viewer's side (viewer.js): camera, controls,
 *  the world's anchors and the second world's load. */
export function createFilm(api, { rec = false, slow = 1, fps = 0 } = {}) {
  let state = 'loading';          // loading, ready, playing, waiting, done, off
  let clock = 0, last = 0, shot = -1, next = 0;
  let anchors = null, path = null;
  const tweens = [], lit = [];    // sliders on the move; [{el, t0}]: controls lit up
  let scrolls = null;             // the panel on its way to a control

  // ------------------------------------------------------------ overlay
  // Every fade and move below runs on the film's clock, not the page's, so
  // a frame-by-frame render (fps > 0) sees the same film as a live one.
  const root = document.createElement('div');
  root.id = 'film';
  root.innerHTML = '<canvas class="marks"></canvas><div class="chap"></div><div class="card"></div><div class="cap"></div>';
  document.body.appendChild(root);
  document.body.classList.add('film');
  const cardEl = root.querySelector('.card'), 
        capEl = root.querySelector('.cap'), chapEl = root.querySelector('.chap');
  const marks = createMarks({ ...api, tilePictures }, root.querySelector('.marks'));
  const ease = (u) => u * u * (3 - 2 * u);
  const clamp01 = (u) => Math.min(1, Math.max(0, u));
  /** A value easing to its target over `dur` seconds of film. */
  function fader(dur, v = 0) {
    let v0 = v, to = v, t0 = 0;
    const at = () => v0 + (to - v0) * ease(clamp01((clock - t0) / dur));
    return { at, set(x) { v0 = at(); to = x; t0 = clock; }, jump(x) { v0 = to = x; } };
  }
  const card = fader(0.7, 1), cap = fader(0.5),
        chap = fader(0.5);

  function showCard(name, hint = '') {
    const c = name && CARDS[name];
    if (!c) { card.set(0); return; }
    cardEl.innerHTML = `<div class="big">${esc(c.big)}</div>`
      + (c.line ? `<div class="line">${esc(c.line)}</div>` : '')
      + `<div class="hint">${esc(hint)}</div>`;
    card.set(1);
  }
  function setHint(text) {
    const h = cardEl.querySelector('.hint');
    if (h) h.textContent = text;
  }
  /** The tileset's tiles from the atlas (north up), each with a centre of its
   *  material in it where it has one, as the viewer joins them: the centre a
   *  rounded square (p-norm ball) of the frame radius, faded over the ring
   *  (figures.py _centre_mask). With the Wang code colours of its edges. */
  let pictures = null;
  function tilePictures() {
    const tt = api.tileTable();
    if (!tt || !tt.img) return null;
    if (pictures && pictures.scene === tt.scene) return pictures.tiles;
    const R = tt.res, src = document.createElement('canvas');
    src.width = tt.img.width; src.height = tt.img.height;
    const sg = src.getContext('2d', { willReadFrequently: true });
    sg.drawImage(tt.img, 0, 0);
    const entry = (k) => sg.getImageData((k % tt.cols) * R, Math.floor(k / tt.cols) * R, R, R);
    const fr = tt.frames, mask = new Float32Array(R * R);
    if (fr) {
      const p = fr.shape || 2, ring = Math.max(fr.ring || 0.15, 1e-6);
      for (let y = 0; y < R; y++) {
        for (let x = 0; x < R; x++) {
          const u = Math.abs(((x + 0.5) / R - 0.5) * tt.size), v = Math.abs(((y + 0.5) / R - 0.5) * tt.size);
          mask[y * R + x] = Math.min(1, Math.max(0, (fr.radius - (u ** p + v ** p) ** (1 / p)) / ring + 0.5));
        }
      }
    }
    const nth = {};
    const tiles = tt.tiles.map((t, i) => {
      const im = entry(i), pool = tt.centres.map((c, j) => [c, j]).filter(([c]) => c.cls === t.cls && c.pool);
      const q = nth[t.cls] = (nth[t.cls] ?? -1) + 1;
      if (fr && pool.length) {
        const ce = entry(tt.tiles.length + pool[q % pool.length][1]).data;
        for (let o = 0; o < R * R; o++) {
          for (let c = 0; c < 3; c++) im.data[4 * o + c] += (ce[4 * o + c] - im.data[4 * o + c]) * mask[o];
        }
      }
      const img = document.createElement('canvas');
      img.width = img.height = R;
      img.getContext('2d').putImageData(im, 0, 0);
      const [n, e, s, w] = t.codes, { h, v } = tt.edgeRGB;
      return { img, cls: t.cls, edges: [h[n % 4], v[e % 4], h[s % 4], v[w % 4]] };
    });
    pictures = { scene: tt.scene, tiles };
    return tiles;
  }
  function showCap(html) {
    if (!html) { cap.set(0); return; }
    capEl.innerHTML = `<div>${html}</div>`;
    cap.jump(0); cap.set(1);
  }
  function showChapter(html) {
    if (!html) { chap.set(0); return; }
    // The same part with a new detail changes in place.
    const same = chap.at() > 0.9 && chapEl.querySelector('i')?.outerHTML === html.slice(0, html.indexOf('</i>') + 4);
    chapEl.innerHTML = html;
    if (!same) chap.jump(0);
    chap.set(1);
  }
  /** Paint the overlay for the clock as it is now. */
  function paint() {
    marks.draw(clock);
    chapEl.style.opacity = chap.at().toFixed(3);
    const c = card.at();
    cardEl.style.opacity = c.toFixed(3);
    cardEl.style.visibility = c > 0.001 ? 'visible' : 'hidden';
    const k = cap.at();
    capEl.style.opacity = k.toFixed(3);
    capEl.style.transform = `translate(-50%, ${(12 * (1 - k)).toFixed(1)}px)`;
  }

  // ------------------------------------------------------------ actions
  function run(e) {
    if ('card' in e) showCard(e.card);
    if ('cap' in e) showCap(e.cap);
    if ('chap' in e) showChapter(e.chap);
    for (const [k, o] of Object.entries(e.mark || {})) marks.show(k, o, clock);
    for (const k of e.unmark || []) marks.hide(k, clock);
    if ('panel' in e) { api.setFigure(!e.panel); api.setResearch(false); }
    if (e.set) for (const [k, v] of Object.entries(e.set)) api.setControl(k, v);
    for (const w of e.tween ? [].concat(e.tween) : []) {
      const el = document.getElementById(w.id);
      if (el) tweens.push({ id: w.id, from: +el.value, to: w.to, t0: clock, s: w.s });
      else console.warn(`demo: no control ${w.id}`);
    }
    if (e.see) {
      // The control a third of the way down the panel, lit up for a moment.
      const p = api.panelEl(), el = document.getElementById(e.see), row = el && (el.closest('.s, label.c') || el);
      if (!p || !row) return;
      const over = row.getBoundingClientRect().top - p.getBoundingClientRect().top - 0.33 * p.clientHeight;
      scrolls = { from: p.scrollTop, to: Math.min(p.scrollHeight - p.clientHeight, Math.max(0, p.scrollTop + over)), t0: clock };
      lit.push({ el: row, t0: clock });
    }
  }
  function animate() {
    for (let i = tweens.length - 1; i >= 0; i--) {
      const w = tweens[i], u = Math.min(1, (clock - w.t0) / w.s);
      api.setControl(w.id, w.from + (w.to - w.from) * ease(u));
      if (u >= 1) tweens.splice(i, 1);
    }
    if (scrolls) {
      const u = Math.min(1, (clock - scrolls.t0) / 0.5);
      api.panelEl().scrollTop = scrolls.from + (scrolls.to - scrolls.from) * ease(u);
      if (u >= 1) scrolls = null;
    }
    for (let i = lit.length - 1; i >= 0; i--) {
      const u = (clock - lit[i].t0) / 2, a = u < 0.7 ? 1 : Math.max(0, 1 - (u - 0.7) / 0.3);
      lit[i].el.style.boxShadow = a > 0 ? `0 0 0 2px rgba(232, 176, 74, ${a.toFixed(2)}), 0 0 18px rgba(232, 176, 74, ${(0.5 * a).toFixed(2)})` : '';
      if (u >= 1) lit.splice(i, 1);
    }
  }

  // ------------------------------------------------------------ worlds
  /** Set a shot's world up: its preset and settings, then the anchors the
   *  camera keys name, once the rebuild has settled. */
  async function setUp(k) {
    const s = SHOTS[k], t0 = performance.now();
    // A world that grows in is not seen whole while it is set up.
    if (s.rise) api.setRise(0, 0, 0.01, 1, 0);
    if (api.scene() !== s.world) await api.switchScene(s.world);
    if (s.terrain) await api.useTerrain(s.terrain.gen, s.terrain.seed, s.terrain.size);
    const t1 = performance.now();
    api.applyPreset(s.preset);
    for (const [id, v] of Object.entries(s.set || {})) api.setControl(id, v);
    // A render has the time a live film does not: full resolution throughout.
    if (fps) api.setControl('autoquality', false);
    await api.settled();
    console.log(`demo: shot ${k} (${s.world}) ready in ${((performance.now() - t0) / 1000).toFixed(1)} s, `
      + `${((performance.now() - t1) / 1000).toFixed(1)} s of it settling`);
    const T = api.tileSize();
    const tile = api.captureCell(s.world === 'river' ? ['gravel'] : ['darker sand']);
    const water = api.waterSpot() || tile;
    const water2 = api.waterAlong(water[0], water[1], 6 * T) || water;
    const at = { tile, water, water2, centre: [0, 0], mid: [(tile[0] + water[0]) / 2, (tile[1] + water[1]) / 2] };
    // [x, y] in tiles from the centre.
    for (const q of s.cam) if (Array.isArray(q.at)) at[q.at.join(',')] = [q.at[0] * T, q.at[1] * T];
    anchors = { T, at };
    marks.clear();
    marks.world(anchors);
    api.prefetch(SHOTS.slice(k + 1).map((q) => q.world));
    path = cameraPath(s, at, T);
    shot = k;
    pose(s.from);
  }
  /** The shot's camera sampled every PATH_DT seconds: the keys, then the
   *  orbit point's height from the ground under it, smoothed, and the
   *  elevation raised where the eye would come closer to the ground than
   *  CLEAR tiles, also smoothed. Set from the ground on every frame, the
   *  camera followed each dune and jiggled. */
  function cameraPath(s, at, T) {
    const ks = s.cam, ts = ks.map((q) => q.t);
    const A = (q) => at[Array.isArray(q.at) ? q.at.join(',') : q.at];
    const n = Math.ceil((s.to - s.from) / PATH_DT) + 1;
    const P = { x: [], y: [], z: [], az: [], el: [], d: [] };
    for (let i = 0; i < n; i++) {
      const t = s.from + i * PATH_DT, ch = (f) => monotone(ts, ks.map(f), t);
      P.x.push(ch((q) => A(q)[0])); P.y.push(ch((q) => A(q)[1]));
      P.az.push(ch((q) => q.az)); P.el.push(ch((q) => q.el));
      P.d.push(Math.exp(ch((q) => Math.log(q.d))) * T);
    }
    P.z = smooth(P.x.map((x, i) => api.surfaceAt(x, P.y[i])), 0.5 / PATH_DT);
    const lift = P.x.map((x, i) => {
      for (let el = P.el[i]; el < 85; el += 0.25) {
        const a = P.az[i] * Math.PI / 180, e = el * Math.PI / 180, d = P.d[i];
        const ex = x + d * Math.cos(e) * Math.cos(a), ey = P.y[i] + d * Math.cos(e) * Math.sin(a);
        if (P.z[i] + d * Math.sin(e) >= api.surfaceAt(ex, ey) + CLEAR * T) return el - P.el[i];
      }
      return 85 - P.el[i];
    });
    const r = Math.round(1.2 / PATH_DT);
    const held = lift.map((_, i) => Math.max(...lift.slice(Math.max(0, i - r), i + r + 1)));
    P.el = smooth(held, 0.4 / PATH_DT).map((v, i) => P.el[i] + v);
    return P;
  }
  function pose(t) {
    const s = SHOTS[shot], P = path, T = anchors.T;
    const u = Math.min(P.x.length - 1, Math.max(0, (t - s.from) / PATH_DT));
    const i = Math.min(P.x.length - 2, Math.floor(u)), f = u - i;
    const at = (a) => (a.length > 1 ? a[i] + (a[i + 1] - a[i]) * f : a[0]);
    api.setCamera([at(P.x), at(P.y), at(P.z)], at(P.az), at(P.el), at(P.d));
    const r = s.rise;
    if (r && t <= r[r.length - 1].t) {
      const rt = r.map((q) => q.t), c = anchors.at[s.riseAt || 'tile'];
      api.setRise(c[0], c[1], monotone(rt, r.map((q) => q.r), t) * T,
                  monotone(rt, r.map((q) => q.band), t) * T, 1.2 * T);
    } else api.setRise(0, 0, 0, 0, 0);
  }

  // ------------------------------------------------------------ control
  async function prepare() {
    showCard('title', 'loading…');
    card.jump(1);
    paint();
    api.prefetch(SHOTS.map((s) => s.world));
    await api.ready();
    api.makeAhead(SHOTS.filter((s) => s.terrain).map((s) => s.terrain));
    api.setFigure(true);
    await setUp(0);
    card.jump(1);
    state = 'ready';
    if (rec) setHint('Space starts · F11 full screen · Esc stops');
    else if (!fps) start();
  }
  function start() {
    if (state !== 'ready') return false;
    setHint('');
    // No title card: the film opens on the capture itself.
    card.jump(0);
    state = 'playing';
    last = performance.now();
    clock = 0; next = 0;
    return true;
  }
  function stop() {
    if (state === 'off') return;
    state = 'off';
    api.setRise(0, 0, 0, 0, 0);
    api.setFlowClock(null);
    root.remove();
    document.body.classList.remove('film');
    api.setFigure(false);
  }
  /** Move the film on by dt seconds: actions, settings, camera. */
  function advance(dt) {
    clock += dt;
    while (next < EVENTS.length && EVENTS[next].t <= clock) run(EVENTS[next++]);
    animate();
    const k = SHOTS.findIndex((s) => clock >= s.from && clock < s.to);
    if (k > shot) {
      state = 'waiting';
      setUp(k).then(() => { state = 'playing'; last = performance.now(); });
      return;
    }
    if (shot >= 0) pose(Math.min(clock, SHOTS[shot].to));
    if (fps) api.setFlowClock(clock);
    if (clock >= END) {
      state = 'done';
      // Shown to a visitor, the viewer is theirs once the film is over.
      if (!rec && !fps) setTimeout(() => { card.set(0); setTimeout(stop, 900); }, 1500);
    }
  }
  /** Called every animation frame by the viewer. */
  function step(now) {
    if (state === 'off') return;
    if (state === 'playing' && !fps) {
      const dt = Math.min(0.05, Math.max(0, (now - last) / 1000)) / slow;
      last = now;
      advance(dt);
    } else if (state === 'done' && !rec && !fps) {
      clock += Math.min(0.05, Math.max(0, (now - last) / 1000)); last = now;
    }
    paint();
  }
  /** One frame of a render (fps > 0): false once the film is over. While
   *  the next world loads it does nothing and says so with 'waiting'. */
  function tick() {
    if (state === 'ready') start();
    if (state === 'waiting') return 'waiting';
    if (state !== 'playing') return false;
    advance(1 / fps);
    // A new shot: its world is loading, so there is no frame to take yet.
    if (state === 'waiting') return 'waiting';
    paint();
    return state !== 'done';
  }

  addEventListener('keydown', (e) => {
    if (state === 'off') return;
    if (e.key === 'Escape') { stop(); e.preventDefault(); e.stopImmediatePropagation(); return; }
    if (e.key === 'F11') return;
    if (e.key === ' ' && state === 'ready' && !fps) start();
    // The film has the camera: no other key reaches the viewer while it plays.
    e.preventDefault(); e.stopImmediatePropagation();
  }, { capture: true });

  return { prepare, start, stop, step, tick,
           state: () => state, clock: () => clock,
           playing: () => state === 'playing' || state === 'waiting',
           active: () => state !== 'off' };
}

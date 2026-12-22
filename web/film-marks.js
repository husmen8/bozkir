// What the demo draws over its world (film.js): the photos and points a
// capture came from, what one tile is made of, the tile set, the maps a
// material was placed by with their formula, the grid a walker stands on.
// A 2D canvas over the view, projected with the viewer's own camera; every
// value comes from the world on screen, from rule.json, or from the
// capture's own solve (media/demo/flight.json).

import { RIVER, RULE } from './landform.js';

const clamp01 = (u) => Math.min(1, Math.max(0, u));
const ease = (u) => { const v = clamp01(u); return v * v * (3 - 2 * v); };
const lerp = (a, b, u) => a + (b - a) * u;
const INK = '#f1ece2', GOLD = '#e8b04a', DIM = '#b9b3a8';

// The maps a rule reads: name, colours low to high.
const MAPS = {
  height: { name: 'height', ramp: [[0.13, 0.25, 0.27], [0.33, 0.50, 0.32], [0.76, 0.68, 0.42], [0.96, 0.93, 0.86]] },
  slope: { name: 'slope', ramp: [[0.05, 0.03, 0.15], [0.42, 0.10, 0.50], [0.88, 0.36, 0.37], [0.99, 0.90, 0.60]] },
  tpi: { name: 'hollow to ridge', ramp: [[0.17, 0.32, 0.78], [0.80, 0.83, 0.86], [0.78, 0.16, 0.16]] },
  sediment: { name: 'sediment', ramp: [[0.16, 0.11, 0.08], [0.52, 0.29, 0.10], [0.93, 0.62, 0.22], [1.0, 0.94, 0.70]] },
  above: { name: 'height over the water', ramp: [[0.92, 0.98, 1.0], [0.40, 0.72, 0.80], [0.16, 0.36, 0.42], [0.10, 0.14, 0.17]] },
  away: { name: 'distance to the water', ramp: [[0.92, 0.98, 1.0], [0.42, 0.66, 0.90], [0.18, 0.30, 0.55], [0.10, 0.12, 0.20]] },
};
const rampAt = (stops, v) => {
  const u = clamp01(v) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(u)), f = u - k;
  return stops[k].map((a, q) => a + (stops[k + 1][q] - a) * f);
};
const rgb = (c, a = 1) => `rgba(${c.map((v) => Math.round(255 * clamp01(v))).join(',')},${a})`;

// How rule.json's terms read in a formula.
const TERMS = { drive: 'sediment', hollow: 'hollow', ridge: 'ridge', slope: 'slope', flat: 'flat', midpos: 'mid-slope' };
const HEIGHTS = { low: 'low ground', high: 'high ground', middle: 'middle height' };

/** A material's score as the rule computes it, in words and weights: its
 *  position's terms at (1 - altitude) and its height term at altitude. */
export function scoreText(position, altitude) {
  const p = RULE.positions[position], n = (v) => v.toFixed(2).replace(/^0/, '');
  return [...Object.entries(p.terms).map(([k, w]) => `${n((1 - altitude) * w)} ${TERMS[k] || k}`),
          `${n(altitude)} ${HEIGHTS[p.height]}`].join('  +  ');
}

export function createMarks(api, canvas) {
  const g = canvas.getContext('2d');
  const on = new Map();               // name -> {t0, end, opts, data}
  let V = null, anchors = null, flight = null;
  const pictures = {};
  const picture = (n) => {
    if (!pictures[n]) { pictures[n] = new Image(); pictures[n].src = `./media/demo/${n}.jpg`; }
    const p = pictures[n];
    return p.complete && p.naturalWidth ? p : null;
  };
  for (const n of ['flight', 'gravel-2', 'grass-1', 'dunes-1']) picture(n);
  fetch('./media/demo/flight.json').then((r) => (r.ok ? r.json() : null)).then((f) => { flight = f; }).catch(() => {});

  // ------------------------------------------------------------ view
  function look() {
    const v = api.view(), d = Math.min(devicePixelRatio || 1, 2);
    const w = Math.round(v.w * d), h = Math.round(v.h * d);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    Object.assign(canvas.style, { left: `${v.x}px`, top: `${v.y}px`, width: `${v.w}px`, height: `${v.h}px` });
    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(0, 0, v.w, v.h);
    V = { ...v, f: (v.h / 2) / Math.tan(v.fov * Math.PI / 360), u: v.h / 720 };
  }
  /** World point to [x, y, depth]; null behind the eye. */
  function at(x, y, z) {
    const b = V.b, dx = x - b.eye[0], dy = y - b.eye[1], dz = z - b.eye[2];
    const k = dx * b.forward[0] + dy * b.forward[1] + dz * b.forward[2];
    if (k < 0.08) return null;
    return [V.w / 2 + V.f * (dx * b.right[0] + dy * b.right[1] + dz * b.right[2]) / k,
            V.h / 2 + V.f * (dx * b.down[0] + dy * b.down[1] + dz * b.down[2]) / k, k];
  }
  const top = (x, y) => api.surfaceAt(x, y);
  /** Whether the ground leaves a point in sight of the eye. */
  function seen(x, y, z) {
    const e = V.b.eye;
    for (let k = 1; k < 16; k++) {
      const u = k / 16;
      if (top(lerp(x, e[0], u), lerp(y, e[1], u)) > lerp(z, e[2], u) + 0.03) return false;
    }
    return true;
  }
  function path(pts) {
    g.beginPath();
    let pen = false;
    for (const p of pts) {
      if (!p) { pen = false; continue; }
      if (pen) g.lineTo(p[0], p[1]); else g.moveTo(p[0], p[1]);
      pen = true;
    }
  }
  const font = (size, bold = false) => { g.font = `${bold ? 600 : 500} ${size * V.u}px system-ui, sans-serif`; g.textAlign = 'left'; g.textBaseline = 'alphabetic'; };
  /** Text beside its subject, on a plate so it reads over stones. */
  function tag(x, y, text, { size = 17, align = 'left', colour = INK, a = 1, bold = false } = {}) {
    const s = size * V.u;
    font(size, bold);
    const w = g.measureText(text).width, x0 = align === 'left' ? x : align === 'right' ? x - w : x - w / 2;
    g.globalAlpha = 0.66 * a; g.fillStyle = '#08090a';
    g.beginPath(); g.roundRect(x0 - 0.5 * s, y - 0.95 * s, w + s, 1.5 * s, 0.25 * s); g.fill();
    g.globalAlpha = a; g.fillStyle = colour;
    g.fillText(text, x0, y + 0.18 * s);
    g.globalAlpha = 1;
  }
  /** A dimension line with end ticks. */
  function rule(p, q, a, text, side) {
    const dx = q[0] - p[0], dy = q[1] - p[1], l = Math.hypot(dx, dy) || 1;
    const nx = -dy / l, ny = dx / l, t = 6 * V.u;
    g.globalAlpha = a; g.strokeStyle = GOLD; g.lineWidth = 2 * V.u;
    g.beginPath(); g.moveTo(p[0], p[1]); g.lineTo(q[0], q[1]);
    for (const e of [p, q]) { g.moveTo(e[0] - nx * t, e[1] - ny * t); g.lineTo(e[0] + nx * t, e[1] + ny * t); }
    g.stroke(); g.globalAlpha = 1;
    tag((p[0] + q[0]) / 2 + side * nx * 26 * V.u, (p[1] + q[1]) / 2 + side * ny * 26 * V.u, text, { align: 'center', a, colour: GOLD, size: 19 });
  }
  /** A picture's rectangle [sx, sy, w, h] drawn into four screen corners. */
  function quad(img, [sx, sy, w, h], q) {
    for (const half of [0, 1]) {               // two triangles, each an affine map
      const [p0, p1, p2] = half ? [q[2], q[3], q[1]] : [q[0], q[1], q[3]], s = half ? -1 : 1;
      g.save();
      g.beginPath(); g.moveTo(p0[0], p0[1]); g.lineTo(p1[0], p1[1]); g.lineTo(p2[0], p2[1]); g.closePath(); g.clip();
      g.transform(s * (p1[0] - p0[0]) / w, s * (p1[1] - p0[1]) / w, s * (p2[0] - p0[0]) / h, s * (p2[1] - p0[1]) / h, p0[0], p0[1]);
      g.drawImage(img, sx, sy, w, h, half ? -w : 0, half ? -h : 0, w, h);
      g.restore();
    }
  }

  // ------------------------------------------------------------ the capture
  /** The drone's photos full on the screen, then each flown to where it was
   *  taken; under them the first points the photos were solved into. */
  function drawFlight(m, u, a) {
    const img = picture('flight');
    if (!flight || !img) return;
    const [ox, oy] = anchors.at.tile, oz = top(ox, oy), cams = flight.cams, FLY = 2.6;
    if (!m.data) {
      m.data = flight.points.map(([x, y]) => 0.9 * Math.hypot(x, y) / 990);     // spreads from the middle
    }
    const grow = u - FLY - 0.7;
    if (grow > 0) {
      flight.points.forEach((q, i) => {
        const f = clamp01((grow - m.data[i]) / 0.4);
        if (!f) return;
        const p = at(ox + q[0] / 100, oy + q[1] / 100, oz + q[2] / 100);
        if (!p) return;
        const s = Math.max(1.6, 0.045 * V.f / p[2]);
        g.globalAlpha = a * f * 0.95; g.fillStyle = `rgb(${q[3]},${q[4]},${q[5]})`;
        g.fillRect(p[0] - s / 2, p[1] - s / 2, s, s);
      });
    }
    const W = cams.map((c) => [ox + c.p[0], oy + c.p[1], oz + c.p[2]]), S = W.map((p) => at(...p));
    const D = 1.35, kx = 0.5 * D * flight.image[0] / flight.focal, ky = 0.5 * D * flight.image[1] / flight.focal;
    // The other photos' places along the flight.
    const rest = ease((u - FLY - 1.0) / 0.6) * a;
    if (rest > 0) {
      g.globalAlpha = 0.35 * rest; g.strokeStyle = GOLD; g.lineWidth = 1.2 * V.u; path(S); g.stroke();
      g.fillStyle = GOLD;
      cams.forEach((c, i) => {
        if (!S[i] || c.t != null) return;
        g.globalAlpha = 0.8 * rest; g.beginPath(); g.arc(S[i][0], S[i][1], Math.min(6 * V.u, Math.max(2, 0.05 * V.f / S[i][2])), 0, 7); g.fill();
      });
    }
    // Three by two over the screen to start with, a thin gap between.
    const gap = 5 * V.u, w3 = (V.w - 4 * gap) / 3, h2 = (V.h - 3 * gap) / 2;
    const shown = cams.map((c, i) => i).filter((i) => cams[i].t != null && S[i]).sort((i, j) => S[j][2] - S[i][2]);
    for (const i of shown) {
      const c = cams[i], w = W[i], hero = c.t < 6;
      const go = hero ? ease((u - FLY - 0.08 * c.t) / 1.5) : 1, b = hero ? ease((u - 0.1 * c.t) / 0.35) * a : ease((u - FLY - 0.9 - 0.03 * c.t) / 0.5) * a;
      if (b <= 0) continue;
      const corner = (sx, sy) => at(...[0, 1, 2].map((q) => w[q] + D * c.r[2][q] + sx * kx * c.r[0][q] + sy * ky * c.r[1][q]));
      let q = [corner(-1, -1), corner(1, -1), corner(1, 1), corner(-1, 1)];
      if (q.some((p) => !p)) continue;
      let src = flight.atlas[c.t];
      if (go < 1) {
        const x = gap + (c.t % 3) * (w3 + gap), y = gap + Math.floor(c.t / 3) * (h2 + gap);
        const r = [[x, y], [x + w3, y], [x + w3, y + h2], [x, y + h2]];
        q = q.map((p, k) => [lerp(r[k][0], p[0], go), lerp(r[k][1], p[1], go)]);
        // Cropped to the screen's shape at first, whole once it is in place.
        const want = lerp(w3 / h2, src[2] / src[3], go), cw = Math.min(src[2], src[3] * want), ch = Math.min(src[3], src[2] / want);
        src = [src[0] + (src[2] - cw) / 2, src[1] + (src[3] - ch) / 2, cw, ch];
      }
      g.globalAlpha = b;
      quad(img, src, q);
      if (go > 0.6) {
        g.globalAlpha = b * (go - 0.6) / 0.4; g.strokeStyle = INK; g.lineWidth = 1.4 * V.u;
        path([...q, q[0]]); g.stroke();
        g.globalAlpha *= 0.55; g.lineWidth = V.u;
        for (const p of q) { path([S[i], p]); g.stroke(); }
      }
    }
    if (u > FLY + 2) {
      const k = ease((u - FLY - 2) / 0.5) * a;
      tag(V.w - 40 * V.u, 48 * V.u, `${flight.solved} photos, ${flight.height.toFixed(0)} m above the ground`, { a: k, align: 'right', size: 21 });
    }
    g.globalAlpha = 1;
  }

  /** One tile: its size, its Gaussians, and the photo each part came from.
   *  opts.links: [{ img, label, at: [x, y] in half tiles, side }]. */
  function drawPiece(m, u, a) {
    const [x, y] = anchors.at.tile, h = anchors.T / 2, k = ease(u / 0.5) * a;
    const cs = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([p, q]) => at(x + p * h, y + q * h, top(x + p * h, y + q * h) + 0.05));
    if (cs.some((p) => !p)) return;
    // The edge lowest on screen carries the measure.
    let best = 0;
    for (let i = 1; i < 4; i++) if (cs[i][1] + cs[(i + 1) % 4][1] > cs[best][1] + cs[(best + 1) % 4][1]) best = i;
    const p = cs[best], q = cs[(best + 1) % 4], o = 24 * V.u;
    rule([p[0], p[1] + o], [q[0], q[1] + o], k, `${anchors.T.toFixed(1)} m`, q[0] > p[0] ? 1 : -1);
    const n = api.splatsAt(x, y), hi = Math.min(...cs.map((c) => c[1]));
    tag(cs.reduce((s, c) => s + c[0], 0) / 4, hi - 34 * V.u, `one tile: ${Math.round(n / 1000)},000 Gaussians`, { a: k, align: 'center', size: 21 });
    m.opts.links.forEach((l, i) => {
      const img = picture(l.img), c = at(x + l.at[0] * h, y + l.at[1] * h, top(x + l.at[0] * h, y + l.at[1] * h) + 0.05);
      if (!img || !c) return;
      const j = ease((u - 0.35 - 0.35 * i) / 0.6) * a, w = 290 * V.u, H = w * 2 / 3, left = l.side === 'left';
      const X = left ? 60 * V.u : V.w - 60 * V.u - w, Y = 236 * V.u;
      g.globalAlpha = j; g.strokeStyle = INK; g.lineWidth = 1.6 * V.u;
      path([[left ? X + w : X, Y + H / 2], c]); g.stroke();
      g.fillStyle = INK; g.beginPath(); g.arc(c[0], c[1], 5 * V.u, 0, 7); g.fill();
      const ih = img.naturalWidth * 2 / 3;
      g.drawImage(img, 0, Math.max(0, (img.naturalHeight - ih) / 2), img.naturalWidth, Math.min(ih, img.naturalHeight), X, Y, w, H);
      g.strokeRect(X, Y, w, H);
      tag(X + 9 * V.u, Y + H + 26 * V.u, l.label, { a: j, size: 20 });
    });
    g.globalAlpha = 1;
  }

  // ------------------------------------------------------------ the tile set
  function drawSet(m, u, a) {
    const tt = api.tilePictures();
    if (!tt) return;
    if (!m.data) {
      const use = new Map();
      for (const c of api.cells()) use.set(c.patch, (use.get(c.patch) || 0) + 1);
      // The tile to follow: the most used one with a copy near the first cell.
      const [x, y] = anchors.at.tile, near = api.cells().filter((c) => Math.hypot(c.x - x, c.y - y) < 4 * anchors.T);
      const best = near.map((c) => c.patch).sort((p, q) => use.get(q) - use.get(p))[0];
      m.data = { best, n: use.get(best), copies: api.cells().filter((c) => c.patch === best) };
    }
    const S = 46 * V.u, G = 8 * V.u, X0 = 34 * V.u, Y0 = 92 * V.u, per = 6, b = 5 * V.u, { best, copies, n } = m.data;
    g.globalAlpha = 0.72 * ease(u / 0.4) * a; g.fillStyle = '#08090a';
    g.beginPath(); g.roundRect(X0 - 14 * V.u, Y0 - 14 * V.u, per * (S + G) + 20 * V.u, Math.ceil(tt.length / per) * (S + G) + 62 * V.u, 6 * V.u); g.fill();
    tt.forEach((t, i) => {
      const x = X0 + (i % per) * (S + G), y = Y0 + Math.floor(i / per) * (S + G), [nn, e, s, w] = t.edges;
      g.globalAlpha = ease((u - 0.03 * i) / 0.4) * a;
      g.drawImage(t.img, x, y, S, S);
      g.fillStyle = rgb(nn); g.fillRect(x, y, S, b);
      g.fillStyle = rgb(s); g.fillRect(x, y + S - b, S, b);
      g.fillStyle = rgb(e); g.fillRect(x + S - b, y, b, S);
      g.fillStyle = rgb(w); g.fillRect(x, y, b, S);
    });
    const k = ease((u - 1.8) / 0.6) * a;
    if (k <= 0) { g.globalAlpha = 1; return; }
    const bx = X0 + (best % per) * (S + G), by = Y0 + Math.floor(best / per) * (S + G), o = 3 * V.u;
    g.globalAlpha = k; g.strokeStyle = INK; g.lineWidth = 3.5 * V.u;
    g.strokeRect(bx - o, by - o, S + 2 * o, S + 2 * o);
    const h = anchors.T / 2, r = api.riseNow();
    for (const c of copies) {
      if (r && Math.hypot(c.x - r[0], c.y - r[1]) > r[2] - r[3]) continue;
      const ring = [[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]].map(([p, q]) => at(c.x + p * h, c.y + q * h, top(c.x + p * h, c.y + q * h) + 0.04));
      const mid = at(c.x, c.y, top(c.x, c.y));
      if (!mid || ring.some((p) => !p) || mid[2] > 16 || !seen(c.x, c.y, top(c.x, c.y) + 0.1)) continue;
      g.globalAlpha = k * clamp01(1.3 - mid[2] / 16); g.lineWidth = 3 * V.u; path(ring); g.stroke();
    }
    g.globalAlpha = 1;
    tag(X0 + 0.2 * S, Y0 + Math.ceil(tt.length / per) * (S + G) + 20 * V.u, `${tt.length} tiles. This one: ${n} times.`, { a: k, size: 19 });
  }

  // ------------------------------------------------------------ the outputs
  /** What this world's materials were placed by: the maps that count here,
   *  one square per tile, the choice they give, and the formula between. */
  function outputs() {
    const R = api.ruleMaps();
    if (!R) return null;
    const n = R.n, tint = (name, val) => ({ name: MAPS[name].name, at: (i) => rampAt(MAPS[name].ramp, val[i]) });
    const choice = { name: 'the choice', at: (i) => {
      const s = 0.35 + 0.65 * R.strength[i];
      return R.colours[i].map((v) => v * s + 0.55 * (1 - s));
    } };
    const kinds = [...new Set(R.cls)].sort().map((k) => ({ k, name: R.names[R.classOf(k)], colour: R.colours[R.cls.indexOf(k)] }));
    const bar = api.barMaps();
    if (bar) {
      const unit = (v, hi) => v.map((q) => q / hi), { depth, reach } = bar, gravel = kinds.find((q) => q.name === 'gravel') || kinds[0];
      return { n, kinds, maps: [tint('above', unit(bar.above, 4 * depth)), tint('away', unit(bar.away, 4 * reach))], choice,
               lines: [[gravel.colour, `gravel where   e^(−height / ${depth.toFixed(1)} m)  ×  e^(−distance / ${reach.toFixed(1)} m)  ×  noise   >  ½`],
                       [kinds.find((q) => q !== gravel)?.colour, 'grass everywhere else']] };
    }
    const alt = api.setting('classaltitude'), pos = RULE.classes[String(kinds.length)] || [];
    return { n, kinds, choice, maps: ['sediment', 'tpi', 'slope', 'height'].filter((k) => R.maps[k]).map((k) => tint(k, R.maps[k])),
             lines: kinds.map((q) => [q.colour, `${q.name}  =  ${scoreText(pos[q.k], alt)}`]).concat([[null, 'the best score takes the tile, up to the share the capture has']]) };
  }
  function drawOutputs(m, u, a) {
    if (!m.data) {
      const o = outputs();
      if (!o) return;
      for (const p of [...o.maps, o.choice]) {
        p.img = document.createElement('canvas');
        p.img.width = p.img.height = o.n;
        const c = p.img.getContext('2d'), im = c.createImageData(o.n, o.n);
        for (let j = 0; j < o.n; j++) for (let i = 0; i < o.n; i++) {
          const v = p.at(j * o.n + i), q = 4 * ((o.n - 1 - j) * o.n + i);      // north up
          im.data[q] = 255 * v[0]; im.data[q + 1] = 255 * v[1]; im.data[q + 2] = 255 * v[2]; im.data[q + 3] = 255;
        }
        c.putImageData(im, 0, 0);
      }
      m.data = o;
    }
    const { maps, choice, lines } = m.data, s = V.u, S = 186 * s, G = 22 * s, arrow = 62 * s;
    const body = maps.length * (S + G) - G + arrow + S, text = 35 * s;
    font(23);
    const wide = Math.max(body, ...lines.map(([, t]) => g.measureText(t).width + 38 * s));
    const W = wide + 48 * s, H = S + 44 * s + lines.length * text + 40 * s, X = (V.w - W) / 2, Y = 74 * s;
    g.globalAlpha = 0.86 * ease(u / 0.5) * a; g.fillStyle = '#0b0c0d';
    g.beginPath(); g.roundRect(X, Y, W, H, 8 * s); g.fill();
    g.imageSmoothingEnabled = false;
    let x = X + (W - body) / 2;
    const y = Y + 22 * s, step = 0.55;
    const draw = (p, k, frame) => {
      g.globalAlpha = k; g.drawImage(p.img, x, y, S, S);
      g.strokeStyle = frame; g.lineWidth = 1.5 * s; g.strokeRect(x, y, S, S);
      font(19); g.fillStyle = INK;
      g.fillText(p.name, x + (S - g.measureText(p.name).width) / 2, y + S + 24 * s);
    };
    maps.forEach((p, i) => { draw(p, ease((u - 0.3 - step * i) / 0.4) * a, 'rgba(241,236,226,.35)'); x += S + G; });
    const t = 0.3 + step * maps.length, k = ease((u - t) / 0.4) * a;
    g.globalAlpha = k; g.fillStyle = GOLD; font(34); g.fillText('→', x - G + (arrow + G) / 2 - 17 * s, y + S / 2 + 12 * s);
    x += arrow - G;
    draw(choice, k, GOLD);
    g.imageSmoothingEnabled = true;
    lines.forEach(([c, line], i) => {
      const q = ease((u - t - 0.5 - 0.3 * i) / 0.4) * a, ly = y + S + 44 * s + (i + 0.72) * text + 8 * s, lx = X + 24 * s;
      g.globalAlpha = q;
      if (c) { g.fillStyle = rgb(c); g.fillRect(lx, ly - 18 * s, 22 * s, 22 * s); }
      font(23); g.fillStyle = c ? INK : DIM; g.fillText(line, lx + (c ? 34 * s : 0), ly);
    });
    g.globalAlpha = 1;
  }

  // ------------------------------------------------------------ the walker's ground
  /** The height field the viewer's own walker stands on, where it is seen. */
  function drawMesh(m, u, a) {
    const s = 0.5, R = 11, e = V.b.eye, cx = Math.round(e[0] / s), cy = Math.round(e[1] / s), N = R / s, r = R * ease(u / 1.6);
    const P = new Map();
    const pt = (i, j) => {
      const k = i * 1000 + j;
      if (P.has(k)) return P.get(k);
      const x = (cx + i) * s, y = (cy + j) * s, z = top(x, y) + 0.05, d = Math.hypot(x - e[0], y - e[1]);
      const v = d < r ? at(x, y, z) : null, q = v && seen(x, y, z + 0.1) ? [v[0], v[1], v[2], d] : null;
      P.set(k, q);
      return q;
    };
    g.strokeStyle = '#8ff5e0'; g.lineWidth = 2 * V.u;
    for (let j = -N; j <= N; j++) for (let i = -N; i <= N; i++) {
      const p = pt(i, j);
      if (!p) continue;
      for (const q of [pt(i + 1, j), pt(i, j + 1)]) {
        if (!q) continue;
        g.globalAlpha = a * clamp01(1.25 - p[3] / R);
        path([p, q]); g.stroke();
      }
    }
    g.globalAlpha = 1;
  }

  // In drawing order.
  const DRAW = { flight: drawFlight, piece: drawPiece, set: drawSet, mesh: drawMesh, outputs: drawOutputs };
  return {
    show(name, opts, t) { if (DRAW[name]) on.set(name, { t0: t, end: null, opts: opts || {} }); },
    hide(name, t) { const m = on.get(name); if (m && m.end == null) m.end = t; },
    clear() { on.clear(); },
    world(a) { anchors = a; },
    draw(clock) {
      look();
      if (!anchors) return;
      for (const name of Object.keys(DRAW)) {
        const m = on.get(name);
        if (!m) continue;
        const a = m.end == null ? 1 : 1 - (clock - m.end) / 0.5;
        if (a <= 0) { on.delete(name); continue; }
        DRAW[name](m, Math.max(0, clock - m.t0), a);
      }
    },
  };
}

/** The marks a plan may name, for its test. */
export const MARKS = ['flight', 'piece', 'set', 'mesh', 'outputs'];
/** A gravel bar's falloffs for a river this wide, metres: with height over
 *  the water and with distance from it (barZone in viewer.js). */
export const barFalloff = (width) => ({
  depth: Math.max(0.1, RIVER.bar_height * Math.min(width / RIVER.width_depth, RIVER.max_depth)),
  reach: RIVER.bar_reach * width,
});

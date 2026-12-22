// Tests for the browser modules that need no WebGL (ordering, merging, the
// material rule, terrain, height fields, tilesets, starter, presets), run
// under node:
//
//   node tests/test_web.mjs

import { starterTileset } from '../web/starter.js';
import { decalVariants, placeDecals } from '../web/decals.js';
import {
  TURN_STEPS, cellHash, poolsByClass, pickCentre, pickTurn, turnCosSin, groundLevel,
  centreShare, keepChance, spotShare, ringNorm, ringProfile, toneTerms, toneAt,
  partnerClass, spotField, spotDraws, fieldAt, fieldReaches, SPOT_WARP, gradedPool,
  SPOT_SHARP, spotSharpness,
} from '../web/frames.js';
import { readFileSync, existsSync } from 'node:fs';
import { monotone, smooth, SHOTS, EVENTS, CARDS, END } from '../web/film.js';
import { MARKS, scoreText, barFalloff } from '../web/film-marks.js';
import { Quality } from '../web/quality.js';
import {
  boundarySign, constraints, drawOrder, violations,
} from '../web/order.js';
import { readZip, pickTileset, describe, writeZip } from '../web/tileset.js';
import { unpack, COMPACT_STRIDE } from '../web/splat.js';
import { HeightField, openness } from '../web/heightfield.js';
import { report } from '../web/benchmark.js';
import { classify, cueWeights, flow, sampleGrid, slope, tpi, wanderField, waterMap, riverChannel, shoreLevel, SHORE, NO_WATER, RIVER, RULE } from '../web/landform.js';
import { generate as generateTerrain, GROUPS as TERRAIN_GROUPS, PROFILES as TERRAIN_PROFILES } from '../web/terrain.js';
import {
  SLOT_BITS, MAX_GROUP, INDEX_BITS, INDEX_MASK,
  packIndex, unpackSlot, unpackIndex,
  boundary, mergeScore, neighbourPairs, mergeGroups, kwayMerge,
} from '../web/merge.js';

let passed = 0;
const failures = [];

function test(name, fn) {
  try { fn(); passed++; }
  catch (e) { failures.push([name, e.message]); }
}
function ok(cond, msg) { if (!cond) throw new Error(msg || 'expected true'); }
function eq(a, b, msg) {
  const x = JSON.stringify(a), y = JSON.stringify(b);
  if (x !== y) throw new Error(`${msg || 'not equal'}: ${x} !== ${y}`);
}
function close(a, b, tol = 1e-9, msg) {
  if (Math.abs(a - b) > tol) throw new Error(`${msg || 'not close'}: ${a} vs ${b}`);
}

/** A flat square grid of `n` by `n` unit cells centred on the origin. */
function grid(n, tile = 1) {
  const half = (n - 1) / 2;
  const out = [];
  for (let j = 0; j < n; j++)
    for (let i = 0; i < n; i++)
      out.push({ i, j, x: (i - half) * tile, y: (j - half) * tile, z: 0 });
  return out;
}

/** The viewer's key: minimum projected depth over the four corners. This is
 *  the quantity that goes degenerate, so the tests need the real thing. */
function nearKey(cells, eye, forward, tile = 1) {
  const h = tile / 2;
  return cells.map((c) => {
    const dz = (c.z || 0) - eye[2];
    let near = Infinity;
    for (const [ox, oy] of [[-h, -h], [h, -h], [-h, h], [h, h]]) {
      const kx = c.x + ox - eye[0], ky = c.y + oy - eye[1];
      const k = kx * forward[0] + ky * forward[1] + dz * forward[2];
      if (k < near) near = k;
    }
    return near;
  });
}

/** Camera on a circle about the origin, looking at it. */
function camera(azDeg, elDeg, dist) {
  const az = azDeg * Math.PI / 180, el = elDeg * Math.PI / 180;
  const eye = [dist * Math.cos(el) * Math.cos(az),
               dist * Math.cos(el) * Math.sin(az),
               dist * Math.sin(el)];
  const n = Math.hypot(...eye);
  return { eye, forward: eye.map((v) => -v / n) };
}

// ---------------------------------------------------------------- order.js

test('a river channel only lowers the ground, is about as wide as asked, and as deep as its pools', () => {
  const n = 128, extent = 60, mz = 4, W = 6;
  const z = generateTerrain({ size: n, seed: 3, profile: 'valley' }).z;
  const r = riverChannel(z, n, { cellM: extent / (n - 1), metresPerZ: mz, width: W });
  let deepest = 0, wet = 0, raised = 0, flowing = 0;
  for (let c = 0; c < n * n; c++) {
    if (r[4 * c] > 1e-9) raised++;
    if (r[4 * c + 1] <= NO_WATER / 2) continue;
    const d = r[4 * c + 1] - (mz * (z[c] - 0.5) + r[4 * c]);
    if (d > 0) { wet++; deepest = Math.max(deepest, d); if (Math.hypot(r[4 * c + 2], r[4 * c + 3]) > 0) flowing++; }
  }
  eq(raised, 0, 'cells raised');
  // Softening the cut deepens it a little where the ground beside was higher.
  const D = Math.min(W / RIVER.width_depth, RIVER.max_depth) * (1 + RIVER.pool_depth);
  ok(deepest > 0.6 * D && deepest < 1.25 * D, `deepest water ${deepest.toFixed(2)} m for ${D.toFixed(2)} m pools`);
  ok(wet > 0 && flowing / wet > 0.99, `${flowing} of ${wet} wet cells have a current`);
  // Wet cells across the map's rows: about the width asked, in metres.
  const runs = [];
  for (let j = 0; j < n; j++) {
    let run = 0, longest = 0;
    for (let i = 0; i < n; i++) {
      const c = j * n + i, L = r[4 * c + 1];
      run = L > NO_WATER / 2 && L - (mz * (z[c] - 0.5) + r[4 * c]) > 0 ? run + 1 : 0;
      longest = Math.max(longest, run);
    }
    if (longest) runs.push(longest * extent / (n - 1));
  }
  runs.sort((a, b) => a - b);
  const mid = runs[runs.length >> 1];
  ok(mid > 0.5 * W && mid < 1.6 * W, `median wet run ${mid.toFixed(1)} m for a ${W} m river`);
});

test('the drawn water meets the ground at the rim and keeps its level inside', () => {
  const n = 256, extent = 36, mz = 3.6, cellM = extent / (n - 1);
  const z = generateTerrain({ size: n, seed: 6, profile: 'valley' }).z;
  const was = riverChannel(z, n, { cellM, metresPerZ: mz, width: 6 });
  const r = shoreLevel(was.slice(), z, n, { cellM, metresPerZ: mz });
  const ground = (c) => mz * (z[c] - 0.5) + was[4 * c];
  const dry = (c) => was[4 * c + 1] <= NO_WATER / 2;
  const reach = Math.ceil(1.1 * SHORE / cellM) + 2;
  let rim = 0, stepWas = 0, step = 0, moved = 0, inside = 0;
  for (let j = 1; j < n - 1; j++) for (let i = 1; i < n - 1; i++) {
    const c = j * n + i;
    for (const k of [0, 2, 3]) if (r[4 * c + k] !== was[4 * c + k]) moved++;
    if (dry(c)) { if (r[4 * c + 1] !== was[4 * c + 1]) moved++; continue; }
    ok(r[4 * c + 1] <= was[4 * c + 1] + 1e-6, 'level never raised');
    ok(r[4 * c + 1] >= Math.min(ground(c), was[4 * c + 1]) - 1e-5, 'level never below the ground');
    if ([c - 1, c + 1, c - n, c + n].some(dry)) {
      rim++;
      stepWas = Math.max(stepWas, was[4 * c + 1] - ground(c));
      step = Math.max(step, r[4 * c + 1] - ground(c));
    }
    let near = false;
    for (let y = Math.max(0, j - reach); y <= Math.min(n - 1, j + reach) && !near; y++)
      for (let x = Math.max(0, i - reach); x <= Math.min(n - 1, i + reach); x++)
        if (dry(y * n + x)) { near = true; break; }
    if (!near) { inside++; if (r[4 * c + 1] !== was[4 * c + 1]) moved++; }
  }
  ok(rim > 100 && inside > 100, `${rim} rim cells, ${inside} inside`);
  ok(stepWas > 0.05, `the test river has a step at its rim (${stepWas.toFixed(3)} m)`);
  ok(step < 1e-4, `step left at the rim ${step.toFixed(4)} m`);
  eq(moved, 0, 'values changed away from the rim');
});

test('the water map draws only the largest river systems, each in one piece', () => {
  const n = 96;
  const z = generateTerrain({ size: n, seed: 1, profile: 'valley' }).z;
  const w = waterMap(z, n);
  // Connected water areas (8-neighbour): one per river system, no lakes apart.
  const seen = new Uint8Array(n * n);
  let pieces = 0, wet = 0;
  for (let k = 0; k < n * n; k++) {
    if (w[k] <= 0 || seen[k]) continue;
    pieces++;
    const stack = [k];
    seen[k] = 1;
    while (stack.length) {
      const c = stack.pop();
      wet++;
      const i = c % n, j = (c / n) | 0;
      for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) {
        const ii = i + a, jj = j + b, q = jj * n + ii;
        if (ii < 0 || jj < 0 || ii >= n || jj >= n || seen[q] || w[q] <= 0) continue;
        seen[q] = 1;
        stack.push(q);
      }
    }
  }
  ok(pieces >= 1 && pieces <= 2, `${pieces} pieces of water`);
  ok(wet / (n * n) < 0.25, `water on ${(100 * wet / (n * n)).toFixed(1)}% of the map`);
});

test('the compact layout decodes as bozkir/pack.py writes it', () => {
  // One record: position (1, -2, 0.5) m, scale 2^-10 on every axis, rgba, rotation (1, 0, 0, 0).
  const buf = new ArrayBuffer(COMPACT_STRIDE), v = new DataView(buf), b = new Uint8Array(buf);
  const pq = (p) => Math.round((p + 4) / 8 * 65535), sq = (l) => Math.round((l + 30) / 34 * 65535);
  [1, -2, 0.5].forEach((p, k) => v.setUint16(2 * k, pq(p), true));
  for (let k = 0; k < 3; k++) v.setUint16(6 + 2 * k, sq(-10), true);
  b.set([200, 100, 50, 255, 255, 128, 128, 128], 12);
  const { n, positions, data, colour } = unpack(buf, COMPACT_STRIDE);
  eq(n, 1);
  ok(Math.abs(positions[0] - 1) < 1e-4 && Math.abs(positions[1] + 2) < 1e-4 && Math.abs(positions[2] - 0.5) < 1e-4);
  ok(Math.abs(data[4] / 2 ** -10 - 1) < 5e-4, `scale ${data[4]}`);
  eq([...colour], [200, 100, 50, 255]);
  ok(Math.abs(data[8] - 1) < 1e-6 && data[3] === 1);
});

test('the sign is positive when the eye is on the second cell\'s side', () => {
  const a = { x: 0, y: 0, z: 0 }, b = { x: 1, y: 0, z: 0 };
  ok(boundarySign(a, b, [10, 0, 0]) > 0, 'eye past b should be positive');
  ok(boundarySign(a, b, [-10, 0, 0]) < 0, 'eye behind a should be negative');
});

test('the sign is the distance to the boundary plane, and is antisymmetric', () => {
  const a = { x: 0, y: 0, z: 0 }, b = { x: 2, y: 0, z: 0 };
  close(boundarySign(a, b, [5, 99, -99]), 4, 1e-9, 'boundary sits at x=1');
  close(boundarySign(a, b, [5, 0, 0]), -boundarySign(b, a, [5, 0, 0]));
});

test('its magnitude is merge.js\'s score, so the two halves agree', () => {
  const a = { i: 0, j: 0, x: 0, y: 0, z: 0 }, b = { i: 0, j: 1, x: 0, y: 1, z: 0 };
  for (const eye of [[3, 0.2, 1], [-4, 2.5, 0.5], [0, 0.5, 9]]) {
    close(Math.abs(boundarySign(a, b, eye)), mergeScore(a, b, eye), 1e-12);
  }
});

test('the depth key really is degenerate along a grid axis', () => {
  // The premise of this whole module. If this stops being true the row-wide
  // flip has a different cause and the fix below is aimed at nothing.
  const cells = grid(9);
  const { eye, forward } = camera(0, 12, 6);
  const keys = nearKey(cells, eye, forward);
  const distinct = new Set(keys.map((v) => v.toFixed(9)));
  eq(distinct.size, 9, '81 cells should collapse to 9 keys at az=0');
});

test('and is not degenerate off-axis', () => {
  const cells = grid(9);
  const { eye, forward } = camera(23, 12, 6);
  const distinct = new Set(nearKey(cells, eye, forward).map((v) => v.toFixed(9)));
  eq(distinct.size, 81, 'every cell should get its own key off-axis');
});

test('a flat grid yields no cycles and no violations', () => {
  const cells = grid(9);
  for (const az of [0, 7, 23, 45, 90, 137]) {
    const { eye, forward } = camera(az, 15, 6);
    const key = nearKey(cells, eye, forward);
    const r = drawOrder(cells, eye, { key });
    eq(r.cycles, 0, `cycle at az=${az}`);
    eq(r.order.length, cells.length, `lost a cell at az=${az}`);
    eq(violations(cells, eye, r.order), 0, `violation at az=${az}`);
  }
});

test('every cell appears exactly once', () => {
  const cells = grid(6);
  const { eye, forward } = camera(31, 20, 5);
  const r = drawOrder(cells, eye, { key: nearKey(cells, eye, forward) });
  eq([...new Set(r.order)].length, cells.length);
});

test('the order is stable across the alignment the key trips on', () => {
  // The measured bug: rotating through az=0 reverses a whole row at once.
  // Under the constraints it must not move at all, since no boundary plane
  // is crossed by a camera turning on the spot at this radius.
  const cells = grid(9);
  const before = camera(-1.5, 12, 6), after = camera(1.5, 12, 6);
  const a = drawOrder(cells, before.eye,
    { key: nearKey(cells, before.eye, before.forward) });
  const b = drawOrder(cells, after.eye,
    { key: nearKey(cells, after.eye, after.forward) });

  const rankA = new Map(a.order.map((c, k) => [c, k]));
  const rankB = new Map(b.order.map((c, k) => [c, k]));
  let flipped = 0;
  for (const [u, v] of neighbourPairs(cells)) {
    if ((rankA.get(u) < rankA.get(v)) !== (rankB.get(u) < rankB.get(v))) flipped++;
  }
  eq(flipped, 0, 'neighbouring pairs swapped across alignment');
});

test('the plain depth key flips the same rotation, which is the baseline', () => {
  // Guards the claim rather than the code: if this ever reports zero, the
  // viewer was fixed elsewhere and the comparison above means nothing.
  const cells = grid(9);
  const rank = (az) => {
    const { eye, forward } = camera(az, 12, 6);
    const key = nearKey(cells, eye, forward);
    const idx = cells.map((_, k) => k);
    // Far to near, tiebroken as viewer.js does it: distance from the middle
    // of the view, descending.
    const side = cells.map((c) => Math.abs(c.x - eye[0]) + Math.abs(c.y - eye[1]));
    idx.sort((p, q) => (key[q] - key[p]) || (side[q] - side[p]));
    return new Map(idx.map((c, k) => [c, k]));
  };
  const a = rank(-1.5), b = rank(1.5);
  let flipped = 0;
  for (const [u, v] of neighbourPairs(cells)) {
    if ((a.get(u) < a.get(v)) !== (b.get(u) < b.get(v))) flipped++;
  }
  ok(flipped > 0, 'expected the unconstrained key to flip pairs here');
});

test('epsilon moves a boundary out of the constraints and into `weak`', () => {
  const cells = grid(3);
  const eye = [6, 0.5, 1.2];            // standing on the y=0.5 plane
  const tight = constraints(cells, eye, { epsilon: 0 });
  const loose = constraints(cells, eye, { epsilon: 1.2 });
  const total = neighbourPairs(cells).length;

  // A sign of exactly zero is weak whatever epsilon is, because the eye is
  // in the plane and neither cell is in front. Here that is the pair either
  // side of y = 0.5, which the camera is standing on.
  eq(tight.weak.length, 3, 'the y=0.5 boundaries are already undecidable');
  ok(loose.weak.length > tight.weak.length, 'epsilon should widen the net');

  // Nothing is lost or double-counted on the way out.
  eq(tight.edges.length + tight.weak.length, total);
  eq(loose.edges.length + loose.weak.length, total);
});

test('the cells a weak boundary drops are the ones merging picks up', () => {
  const cells = grid(3);
  const eye = [6, 0.5, 1.2];
  const { weak } = constraints(cells, eye, { epsilon: 0.2 });
  const { groupOf } = mergeGroups(cells, eye, { threshold: 0.2 });
  for (const [a, b] of weak) {
    eq(groupOf[a], groupOf[b], `pair ${a},${b} left unmerged and unordered`);
  }
});

test('merged groups ordered as one are contiguous and keep every other constraint', () => {
  // GSWT's criterion merges the pairs across the grid lines under the eye
  // all the way to the horizon, and cell-by-cell order splits most groups
  // (91% of 3,800 random views with a merge on this grid; this eye is one).
  const cells = grid(8);
  const eye = [-1.91, 3.14, 1.82];
  const { groupOf, groups } = mergeGroups(cells, eye, { threshold: 0.5 });
  ok(groups.some((g) => g.length > 1), 'the case must merge something');
  const key = cells.map((c) => Math.hypot(c.x - eye[0], c.y - eye[1]));
  const plain = drawOrder(cells, eye, { key }).order;
  const r = drawOrder(cells, eye, { key, groupOf });
  eq(r.order.length, cells.length, 'no cell lost');
  eq([...new Set(r.order)].length, cells.length, 'or duplicated');
  const pos = new Int32Array(cells.length);
  r.order.forEach((k, p) => { pos[k] = p; });
  const ppos = new Int32Array(cells.length);
  plain.forEach((k, p) => { ppos[k] = p; });
  const split = (at) => groups.filter((g) => {
    const p = g.map((k) => at[k]);
    return Math.max(...p) - Math.min(...p) + 1 !== g.length;
  }).length;
  ok(split(ppos) > 0, 'cell-by-cell order splits a group (the stripe)');
  eq(split(pos), 0, 'grouped order keeps every group together');
  const { edges } = constraints(cells, eye, {});
  const broken = edges.filter(([u, v]) => groupOf[u] !== groupOf[v] && pos[u] > pos[v]).length;
  eq(broken, 0, 'no constraint between different groups broken');
});

test('a cycle is survived rather than thrown', () => {
  // Three cells lifted to different heights so their boundary planes tilt
  // enough to disagree. Constructed by search, not by hand.
  let found = null;
  for (let t = 0; t < 4000 && !found; t++) {
    const cells = grid(3).map((c) => ({ ...c, z: Math.sin(t * 0.7 + c.i * 2.3 + c.j * 1.9) * 3 }));
    const eye = [1.5, 1.5, 0.4];
    const r = drawOrder(cells, eye, {});
    if (r.cycles > 0) found = [cells, r];
  }
  if (found) {
    const [cells, r] = found;
    eq(r.order.length, cells.length, 'a cycle must not lose cells');
    eq([...new Set(r.order)].length, cells.length, 'or duplicate them');
  } else {
    ok(true, 'no cycle constructed; the guard is untriggered, not wrong');
  }
});

test('an empty or single-cell set is handled', () => {
  eq(drawOrder([], [0, 0, 1], {}).order, []);
  eq(drawOrder([{ i: 0, j: 0, x: 0, y: 0, z: 0 }], [0, 0, 1], {}).order, [0]);
});

// ---------------------------------------------------------------- merge.js

test('the slot packing round-trips to the documented limits', () => {
  eq(MAX_GROUP, 8);
  eq(INDEX_BITS, 29);
  const maxIndex = INDEX_MASK;
  ok(maxIndex >= 536870911, '29 bits should hold 536 million splats');
  for (const slot of [0, 1, 7]) {
    for (const idx of [0, 1, 12345678, maxIndex]) {
      const v = packIndex(slot, idx);
      eq(unpackSlot(v), slot, `slot ${slot} idx ${idx}`);
      eq(unpackIndex(v), idx, `slot ${slot} idx ${idx}`);
    }
  }
});

test('the packed word stays unsigned at the top slot', () => {
  // The high bit is set once slot >= 4; without the >>> 0 this reads back
  // negative and the index buffer silently takes garbage.
  const v = packIndex(7, INDEX_MASK);
  ok(v > 0, 'packed word went negative');
  ok(v <= 0xFFFFFFFF);
  eq(SLOT_BITS, 3);
});

test('the boundary normal points from the first cell to the second', () => {
  const b = boundary({ x: 0, y: 0, z: 0 }, { x: 0, y: 2, z: 0 });
  eq(b.mid, [0, 1, 0]);
  eq(b.normal, [0, 1, 0]);
  close(Math.hypot(...b.normal), 1, 1e-12, 'normal must be unit');
});

test('the normal tilts when relief lifts the two cells unequally', () => {
  const b = boundary({ x: 0, y: 0, z: 0 }, { x: 0, y: 1, z: 1 });
  ok(Math.abs(b.normal[2]) > 0.7, 'a 45 degree step should tilt the plane');
  close(Math.hypot(...b.normal), 1, 1e-12);
});

test('the score is the perpendicular distance, indifferent to range', () => {
  // The docstring in merge.js claims a distant edge-on boundary scores high.
  // It does not, and should not: lying in the plane is what the criterion
  // detects, at any range. This pins the behaviour the code actually has.
  const a = { x: 0, y: 0, z: 0 }, b = { x: 0, y: 1, z: 0 };
  close(mergeScore(a, b, [3, 0.5, 0]), 0, 1e-12, 'eye in the plane, near');
  close(mergeScore(a, b, [900, 0.5, 0]), 0, 1e-12, 'eye in the plane, far');
  close(mergeScore(a, b, [0, 4.5, 0]), 4, 1e-12, 'eye off the plane');
});

test('neighbour pairs are counted once each, not twice', () => {
  eq(neighbourPairs(grid(3)).length, 12);      // 2 * 3 * 2
  eq(neighbourPairs(grid(9)).length, 144);     // 2 * 9 * 8
  const seen = new Set();
  for (const [a, b] of neighbourPairs(grid(4))) {
    const k = [a, b].sort((p, q) => p - q).join(',');
    ok(!seen.has(k), 'duplicate pair');
    seen.add(k);
  }
});

test('a gap in the grid produces no pair across it', () => {
  const cells = grid(3).filter((c) => !(c.i === 1 && c.j === 1));
  const pairs = neighbourPairs(cells);
  eq(pairs.length, 8, 'the centre cell\'s four boundaries should be gone');
});

test('merging groups the boundaries the camera is standing on', () => {
  // Camera on the +x axis: the y-normal boundaries at |y| = 0.5 are the ones
  // it lies in the plane of, so a 3x3 grid should fuse into columns.
  const cells = grid(3);
  const g = mergeGroups(cells, [6, 0, 1.2], { threshold: 0.75 });
  eq(g.groups.length, 3, 'expected three merged columns');
  for (const grp of g.groups) eq(grp.length, 3);
  eq(g.pairsMerged, 6);
});

test('a threshold of zero merges nothing and still covers every cell', () => {
  const cells = grid(4);
  const g = mergeGroups(cells, [6, 0.3, 1.2], { threshold: 0 });
  eq(g.pairsMerged, 0);
  eq(g.groups.length, cells.length, 'every cell should be its own group');
  eq([...new Set(g.groupOf)].length, cells.length);
});

test('the cap is respected however low the scores go', () => {
  const cells = grid(9);
  // Eye far along z: every boundary plane passes near it, so without the cap
  // the whole grid would chain into one group.
  const g = mergeGroups(cells, [0, 0, 500], { threshold: 1e9, cap: MAX_GROUP });
  for (const grp of g.groups) ok(grp.length <= MAX_GROUP, `group of ${grp.length}`);
  const total = g.groups.reduce((s, x) => s + x.length, 0);
  eq(total, cells.length, 'cap must not drop cells');
});

test('groups partition the cells: every cell in exactly one', () => {
  const cells = grid(5);
  const g = mergeGroups(cells, [3, 0.5, 2], { threshold: 1.0 });
  const seen = new Set();
  for (let gi = 0; gi < g.groups.length; gi++) {
    for (const k of g.groups[gi]) {
      ok(!seen.has(k), `cell ${k} in two groups`);
      seen.add(k);
      eq(g.groupOf[k], gi, `groupOf disagrees for cell ${k}`);
    }
  }
  eq(seen.size, cells.length);
});

test('the cheapest boundaries are the ones that survive the cap', () => {
  // Merging is transitive, so when the cap bites something has to be
  // dropped. It should be the boundary the camera is furthest from.
  const cells = [];
  for (let j = 0; j < 12; j++) cells.push({ i: 0, j, x: 0, y: j, z: 0 });
  const eye = [0, 0, 0];                 // nearest boundary at y=0.5
  const g = mergeGroups(cells, eye, { threshold: 1e9, cap: 4 });
  eq(g.groupOf[0], g.groupOf[1], 'the nearest boundary should have merged');
  const last = cells.length - 1;
  ok(g.groupOf[last] !== g.groupOf[0], 'the furthest should not have');
});

test('a k-way merge interleaves far to near and keeps every splat', () => {
  const out = kwayMerge([
    { slot: 0, order: [0, 1, 2], depth: [9, 5, 1] },
    { slot: 1, order: [7, 8],    depth: [7, 3] },
  ]);
  eq(Array.from(out).map((v) => [unpackSlot(v), unpackIndex(v)]),
     [[0, 0], [1, 7], [0, 1], [1, 8], [0, 2]]);
});

test('the merged depths are non-increasing for any stream count', () => {
  const streams = [];
  let rng = 12345;
  const rand = () => (rng = (rng * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
  for (let s = 0; s < MAX_GROUP; s++) {
    const d = Array.from({ length: 40 }, () => rand() * 10).sort((a, b) => b - a);
    streams.push({ slot: s, order: d.map((_, k) => k), depth: d });
  }
  const out = kwayMerge(streams);
  eq(out.length, MAX_GROUP * 40);
  let prev = Infinity;
  for (const v of out) {
    const d = streams[unpackSlot(v)].depth[unpackIndex(v)];
    ok(d <= prev + 1e-12, `depth rose from ${prev} to ${d}`);
    prev = d;
  }
});

test('a single stream merges to itself, tagged', () => {
  const out = kwayMerge([{ slot: 5, order: [3, 1, 2], depth: [9, 4, 0] }]);
  eq(Array.from(out).map(unpackIndex), [3, 1, 2]);
  eq(Array.from(out).map(unpackSlot), [5, 5, 5]);
});

test('an empty stream alongside a full one is skipped, not stalled', () => {
  const out = kwayMerge([
    { slot: 0, order: [], depth: [] },
    { slot: 1, order: [4, 5], depth: [2, 1] },
  ]);
  eq(out.length, 2);
  eq(Array.from(out).map(unpackIndex), [4, 5]);
});


// ------------------------------------------------------- sort-worker.js

/** Load the worker in a stub `self` so its message handler can be driven
 *  from node. It is a classic worker, so there is nothing to import. */
async function loadWorker() {
  const fs = await import('fs');
  const src = fs.readFileSync(new URL('../web/sort-worker.js', import.meta.url), 'utf8');
  const sandbox = { onmessage: null, postMessage: null };
  const fn = new Function('self', 'performance', src);
  fn(sandbox, performance);
  return {
    send(msg) {
      return new Promise((res) => { sandbox.postMessage = res; sandbox.onmessage({ data: msg }); });
    },
  };
}

/** A scene of `n` splats in `p` equal patches, positions from a fixed seed. */
function scene(n, p) {
  let s = 99;
  const rand = () => (s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff;
  const pos = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) pos[i] = (rand() - 0.5) * 2;
  const per = Math.floor(n / p), patches = [];
  for (let k = 0; k < p; k++) patches.push({ start: k * per, count: per });
  return { pos, patches };
}

const workerTests = [];
function wtest(name, fn) { workerTests.push([name, fn]); }

wtest('the worker\'s packing constants match merge.js', async () => {
  const fs = await import('fs');
  const src = fs.readFileSync(new URL('../web/sort-worker.js', import.meta.url), 'utf8');
  const m = src.match(/const SLOT_BITS = (\d+);/);
  ok(m, 'SLOT_BITS not found in the worker');
  eq(Number(m[1]), SLOT_BITS, 'the two copies have drifted');
});

wtest('a merged group is sorted far to near across all its cells', async () => {
  const w = await loadWorker();
  const { pos, patches } = scene(6000, 3);
  await w.send({ type: 'init', positions: pos.buffer.slice(0), patches });
  const fwd = [0.6, 0.8, 0.0], eye = [2, -1, 0.5];
  const cells = [
    { patch: 0, start: patches[0].start, count: patches[0].count, offset: [0, 0, 0] },
    { patch: 1, start: patches[1].start, count: patches[1].count, offset: [1, 0, 0] },
  ];
  const r = await w.send({ type: 'mergeGroups', forward: fwd, eye, groups: [cells], seq: 1 });
  eq(r.type, 'mergedGroups');
  const order = new Uint32Array(r.orders[0]);
  eq(order.length, cells[0].count + cells[1].count, 'lost splats');

  const depthOf = (v) => {
    const c = cells[unpackSlot(v)], i = unpackIndex(v);
    const sh = c.offset[0] * fwd[0] + c.offset[1] * fwd[1] + c.offset[2] * fwd[2];
    return (pos[3 * i] - eye[0]) * fwd[0] + (pos[3 * i + 1] - eye[1]) * fwd[1]
         + (pos[3 * i + 2] - eye[2]) * fwd[2] + sh;
  };
  // Quantised to 16 bits, so the guarantee is monotonic within one bucket.
  let prev = Infinity, span = 0;
  for (const v of order) span = Math.max(span, Math.abs(depthOf(v)));
  const tol = 2 * span / 65535;
  for (const v of order) {
    const d = depthOf(v);
    ok(d <= prev + tol, `depth rose by more than one bucket: ${prev} -> ${d}`);
    prev = Math.min(prev, d);
  }
});

wtest('both cells are genuinely interleaved, not stacked', async () => {
  // The whole point. If one cell's splats all preceded the other's, the
  // merge would have achieved nothing over drawing them in sequence.
  const w = await loadWorker();
  const { pos, patches } = scene(4000, 2);
  await w.send({ type: 'init', positions: pos.buffer.slice(0), patches });
  const cells = [
    { patch: 0, start: patches[0].start, count: patches[0].count, offset: [0, 0, 0] },
    { patch: 1, start: patches[1].start, count: patches[1].count, offset: [0, 0.2, 0] },
  ];
  const r = await w.send({ type: 'mergeGroups', forward: [0, 1, 0], eye: [0, -5, 0], groups: [cells], seq: 2 });
  const order = new Uint32Array(r.orders[0]);
  let swaps = 0;
  for (let i = 1; i < order.length; i++) {
    if (unpackSlot(order[i]) !== unpackSlot(order[i - 1])) swaps++;
  }
  ok(swaps > order.length / 10, `only ${swaps} alternations in ${order.length}`);
});

wtest('the counting sort agrees with kwayMerge, the exact reference', async () => {
  const w = await loadWorker();
  const { pos, patches } = scene(3000, 2);
  await w.send({ type: 'init', positions: pos.buffer.slice(0), patches });
  const fwd = [0, 0, 1], eye = [0, 0, -3];
  const cells = [
    { patch: 0, start: patches[0].start, count: patches[0].count, offset: [0, 0, 0] },
    { patch: 1, start: patches[1].start, count: patches[1].count, offset: [0, 0, 0.3] },
  ];
  const r = await w.send({ type: 'mergeGroups', forward: fwd, eye, groups: [cells], seq: 3 });
  const got = new Uint32Array(r.orders[0]);

  // Same thing the slow, exact way: sort each cell, then merge the two.
  const streams = cells.map((c, s) => {
    const idx = [];
    for (let i = c.start; i < c.start + c.count; i++) idx.push(i);
    const sh = c.offset[2] * fwd[2];
    const d = (i) => (pos[3 * i + 2] - eye[2]) * fwd[2] + sh;
    idx.sort((a, b) => d(b) - d(a));
    return { slot: s, order: idx, depth: idx.map(d) };
  });
  const want = kwayMerge(streams);
  eq(got.length, want.length);

  // Bucket quantisation can reorder splats that fall in the same bucket, so
  // compare the depth sequences rather than the index sequences.
  const dg = Array.from(got).map((v) => streams[unpackSlot(v)].depth[
    streams[unpackSlot(v)].order.indexOf(unpackIndex(v))]);
  const dw = Array.from(want).map((v) => streams[unpackSlot(v)].depth[
    streams[unpackSlot(v)].order.indexOf(unpackIndex(v))]);
  let maxGap = 0;
  for (let i = 0; i < dg.length; i++) maxGap = Math.max(maxGap, Math.abs(dg[i] - dw[i]));
  const span = Math.max(...dw) - Math.min(...dw);
  ok(maxGap < 3 * span / 65535,
     `counting sort strays ${(maxGap / span * 65535).toFixed(1)} buckets from exact`);
});

wtest('an eight-cell group stays inside the slot budget', async () => {
  const w = await loadWorker();
  const { pos, patches } = scene(8000, MAX_GROUP);
  await w.send({ type: 'init', positions: pos.buffer.slice(0), patches });
  const cells = patches.map((p, s) => ({
    patch: s, start: p.start, count: p.count, offset: [s * 0.1, 0, 0] }));
  const r = await w.send({ type: 'mergeGroups', forward: [1, 0, 0], eye: [-4, 0, 0], groups: [cells], seq: 4 });
  const order = new Uint32Array(r.orders[0]);
  eq(order.length, 8000);
  const slots = new Set(Array.from(order).map(unpackSlot));
  eq(slots.size, MAX_GROUP, 'every cell should appear');
  for (const v of order) ok(unpackIndex(v) < 8000, 'index escaped its field');
});

wtest('several groups come back in the order they were sent', async () => {
  const w = await loadWorker();
  const { pos, patches } = scene(6000, 3);
  await w.send({ type: 'init', positions: pos.buffer.slice(0), patches });
  const g = (ks) => ks.map((k, s) => ({
    patch: k, start: patches[k].start, count: patches[k].count, offset: [s, 0, 0] }));
  const r = await w.send({ type: 'mergeGroups', forward: [1, 0, 0], eye: [-9, 0, 0],
                           groups: [g([0, 1]), g([2])], seq: 5 });
  eq(r.sizes, [4000, 2000]);
  eq(r.seq, 5, 'the sequence number must come back so stale frames can be dropped');
});

wtest('an empty group is survived', async () => {
  const w = await loadWorker();
  const { pos, patches } = scene(2000, 2);
  await w.send({ type: 'init', positions: pos.buffer.slice(0), patches });
  const r = await w.send({ type: 'mergeGroups', forward: [1, 0, 0], eye: [0, 0, 0],
                           groups: [[]], seq: 6 });
  eq(r.sizes, [0]);
});


// -------------------------------------------------------- tileset.js

/** Build a zip in memory. Stored entries only, which is all the reader
 *  needs to be handed to prove it walks the central directory correctly;
 *  deflated archives are covered by the fixtures written from python. */
function zipOf(entries) {
  const enc = new TextEncoder();
  const locals = [], central = [];
  let offset = 0;
  for (const [name, data] of entries) {
    const nb = enc.encode(name);
    const body = typeof data === 'string' ? enc.encode(data) : data;
    const lh = new Uint8Array(30 + nb.length);
    const lv = new DataView(lh.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(8, 0, true);                 // stored
    lv.setUint32(18, body.length, true);
    lv.setUint32(22, body.length, true);
    lv.setUint16(26, nb.length, true);
    lh.set(nb, 30);
    locals.push(lh, body);

    const ch = new Uint8Array(46 + nb.length);
    const cv = new DataView(ch.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(10, 0, true);
    cv.setUint32(20, body.length, true);
    cv.setUint32(24, body.length, true);
    cv.setUint16(28, nb.length, true);
    cv.setUint32(42, offset, true);
    ch.set(nb, 46);
    central.push(ch);
    offset += lh.length + body.length;
  }
  const cdSize = central.reduce((t, c) => t + c.length, 0);
  const eocd = new Uint8Array(22);
  const ev = new DataView(eocd.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, cdSize, true);
  ev.setUint32(16, offset, true);
  const parts = [...locals, ...central, eocd];
  const total = parts.reduce((t, p) => t + p.length, 0);
  const out = new Uint8Array(total);
  let w = 0;
  for (const p of parts) { out.set(p, w); w += p.length; }
  return out.buffer;
}

const META = JSON.stringify({ size: 1.5, wang: true, lod: 4 });

wtest('a stored zip round-trips to the same bytes', async () => {
  const splat = new Uint8Array(64).map((_, i) => i * 3 % 251);
  const m = await readZip(zipOf([['a.splat', splat], ['a.json', META]]));
  eq(m.size, 2);
  eq(Array.from(m.get('a.splat')), Array.from(splat), 'splat bytes changed');
});

wtest('the tileset is picked out of a folder with junk beside it', async () => {
  const splat = new Uint8Array(64).fill(7);
  const m = await readZip(zipOf([
    ['scene/scene.splat', splat],
    ['scene/scene.json', META],
    ['__MACOSX/._scene.splat', 'junk'],
    ['scene/.DS_Store', 'junk'],
  ]));
  const t = pickTileset(m);
  eq(t.name, 'scene.splat', 'picked the shadow file or the wrong one');
  eq(t.buffer.byteLength, 64);
  eq(t.meta.size, 1.5);
});

wtest('the largest .splat wins when several are present', async () => {
  const m = await readZip(zipOf([
    ['small.splat', new Uint8Array(16)],
    ['big.splat', new Uint8Array(256)],
    ['big.json', META],
  ]));
  eq(pickTileset(m).name, 'big.splat');
});

wtest('the .json matching the chosen .splat is preferred', async () => {
  const m = await readZip(zipOf([
    ['big.splat', new Uint8Array(256)],
    ['other.json', JSON.stringify({ size: 99 })],
    ['big.json', META],
  ]));
  eq(pickTileset(m).meta.size, 1.5, 'took the wrong json');
});

wtest('a tileset with no metadata opens, and says so', async () => {
  const m = await readZip(zipOf([['a.splat', new Uint8Array(32)]]));
  const t = pickTileset(m);
  eq(t.meta, null);
  const d = describe(t.meta);
  eq(d.size, null, 'a guessed tile size would be worse than none');
  ok(d.note, 'the caller has to be able to tell the person');
});

wtest('broken JSON is refused by name rather than silently dropped', async () => {
  const m = await readZip(zipOf([['a.splat', new Uint8Array(32)], ['a.json', '{oops']]));
  let msg = '';
  try { pickTileset(m); } catch (e) { msg = e.message; }
  ok(msg.includes('a.json'), `unhelpful error: ${msg}`);
});

wtest('a zip with no .splat is refused', async () => {
  const m = await readZip(zipOf([['readme.txt', 'hello']]));
  let threw = false;
  try { pickTileset(m); } catch (e) { threw = true; }
  ok(threw, 'an empty tileset should not load');
});

wtest('something that is not a zip is refused', async () => {
  let msg = '';
  try { await readZip(new Uint8Array(400).buffer); } catch (e) { msg = e.message; }
  ok(msg.includes('zip'), `unhelpful error: ${msg}`);
});

wtest('a trailing comment does not hide the end record', async () => {
  // The end record is found by scanning back, so a comment after it must
  // not stop the scan.
  const base = new Uint8Array(zipOf([['a.splat', new Uint8Array(8)]]));
  const withComment = new Uint8Array(base.length + 300);
  withComment.set(base);
  new DataView(withComment.buffer).setUint16(base.length - 22 + 20, 300, true);
  const m = await readZip(withComment.buffer);
  eq(m.size, 1);
});


wtest('a written zip reads back through the viewer\'s reader', async () => {
  const splat = new Uint8Array(300).map((_, i) => (i * 7) % 251);
  const z = writeZip([['x.splat', splat], ['x.json', new TextEncoder().encode(META)]]);
  const back = await readZip(z.buffer.slice(z.byteOffset, z.byteOffset + z.length));
  eq(back.size, 2);
  eq(Array.from(back.get('x.splat')), Array.from(splat), 'bytes changed');
  eq(pickTileset(back).meta.size, 1.5);
});

wtest('a written zip carries correct CRCs', async () => {
  // The reader ignores the CRC field; an archiver does not. A zip that
  // only this reader can open would be useless for handing frames to
  // pop_metric.py.
  const z = writeZip([['a.txt', new TextEncoder().encode('hello world')]]);
  const view = new DataView(z.buffer, z.byteOffset, z.byteLength);
  // Local header CRC sits at offset 14, and 'hello world' has a known one.
  eq(view.getUint32(14, true) >>> 0, 0x0d4a1185, 'CRC-32 is wrong');
});

wtest('an empty zip is still a valid zip', async () => {
  const z = writeZip([]);
  const back = await readZip(z.buffer.slice(z.byteOffset, z.byteOffset + z.length));
  eq(back.size, 0);
});


// ----------------------------------------------------- heightfield.js

/** A field with a known shape: a ridge along x, flat along y. */
function ridge(w = 16, h = 16) {
  const z = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      z[y * w + x] = Math.sin((x / (w - 1)) * Math.PI);
    }
  }
  return new HeightField(z, w, h, { metres_range: 8 }, 'test');
}

test('a height field samples its own corners', () => {
  const z = new Float32Array([0, 1, 0.25, 0.75]);   // 2x2
  const f = new HeightField(z, 2, 2, {}, 't').fitTo(2);
  // Centred: world -1..1 maps across the field.
  close(f.sample(-1, 1), 0, 1e-6, 'top left');
  close(f.sample(1, 1), 1, 1e-6, 'top right');
});

test('sampling is bilinear, not nearest', () => {
  const z = new Float32Array([0, 1, 0, 1]);
  const f = new HeightField(z, 2, 2, {}, 't').fitTo(2);
  const mid = f.sample(0, 0);
  ok(mid > 0.2 && mid < 0.8, `midpoint read ${mid}, expected about 0.5`);
});

test('beyond the field the surface is continuous, not cliffed', () => {
  // Wrapping a small field puts a cliff (read as a ridge) at every repeat;
  // mirroring is continuous by construction.
  const f = ridge(32, 32).fitTo(10);
  const e = 5.0;                       // the field's own edge
  for (const d of [0.02, 0.1, 0.4]) {
    const inside = f.sample(e - d, 0);
    const outside = f.sample(e + d, 0);
    close(inside, outside, 1e-6,
          `a step across the edge at ${d}: ${inside} vs ${outside}`);
  }
});

test('mirroring repeats with period two, not one', () => {
  // The reflected copy is a reflection, not a duplicate: going out one
  // width lands on the mirror image, two widths on the original.
  const f = ridge(32, 32).fitTo(10);
  for (const x of [-3.1, 0.0, 2.7]) {
    close(f.sample(x, 0), f.sample(x + 20, 0), 1e-6,
          `period is not two widths at x=${x}`);
  }
});

test('fitTo rescales rather than resampling', () => {
  const f = ridge();
  const a = f.fitTo(10).sample(2.5, 0);
  const b = f.fitTo(20).sample(5.0, 0);
  close(a, b, 1e-6, 'the same relative position gave different heights');
});

test('the ridge is where the ridge is', () => {
  // The whole point: a sampled field has to put its landforms where the
  // source put them, or a rule reading the terrain reads the wrong place.
  const f = ridge(32, 32).fitTo(10);
  const middle = f.sample(0, 0);
  const side = f.sample(-4.9, 0);
  ok(middle > side + 0.5, `ridge ${middle} is not above the flank ${side}`);
});

test('a flat field samples flat everywhere', () => {
  const f = new HeightField(new Float32Array(64).fill(0.5), 8, 8, {}, 't')
    .fitTo(4);
  for (const [x, y] of [[0, 0], [1, 1], [-1.9, 1.9], [0.3, -0.7]]) {
    close(f.sample(x, y), 0.5, 1e-6, `at ${x},${y}`);
  }
});

test('metres come back when the sidecar carried them', () => {
  eq(ridge().metresPerUnit, 8);
  eq(new HeightField(new Float32Array(4), 2, 2, {}, 't').metresPerUnit, null);
});

// ------------------------------------------------------- benchmark.js

test('the sweep report names the limit it found', () => {
  const sortBound = [
    { grid: 4, cells: 16, splats: 1e5, calls: 16, sortMs: 2, fps: 60, worstMs: 18 },
    { grid: 16, cells: 256, splats: 4e5, calls: 60, sortMs: 40, fps: 40, worstMs: 30 },
  ];
  ok(report(sortBound).includes('sorting is the limit'),
     'a sort growing faster than the frame was not identified');

  const callBound = [
    { grid: 4, cells: 16, splats: 1e5, calls: 16, sortMs: 2, fps: 60, worstMs: 18 },
    { grid: 48, cells: 2304, splats: 4e5, calls: 900, sortMs: 3, fps: 25, worstMs: 60 },
  ];
  ok(report(callBound).includes('draw calls'),
     'a draw-call ceiling was not identified');
});

test('the report says where 60 and 30 fps ran out', () => {
  const rows = [
    { grid: 8, cells: 64, splats: 2e5, calls: 30, sortMs: 2, fps: 60, worstMs: 18 },
    { grid: 16, cells: 256, splats: 6e5, calls: 90, sortMs: 4, fps: 45, worstMs: 26 },
    { grid: 24, cells: 576, splats: 1e6, calls: 150, sortMs: 6, fps: 20, worstMs: 60 },
  ];
  const text = report(rows);
  ok(text.includes('60 fps up to grid 8'), text);
  ok(text.includes('30 fps up to grid 16'), text);
});

test('an empty sweep reports nothing rather than dividing by zero', () => {
  eq(report([]), 'nothing measured');
});


// ------------------------------------------------------- landform.js

/** A V-shaped valley running along y, tilted so water flows down it. */
function vGrid(n = 24) {
  const z = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      z[j * n + i] = Math.abs(i - (n - 1) / 2) * 0.5 + (n - j) * 0.2;
    }
  }
  return z;
}

test('slope reads a plane as its gradient', () => {
  const n = 12;
  const z = new Float64Array(n * n);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) z[j * n + i] = i * 0.3;
  const s = slope(z, n);
  close(s[6 * n + 6], 0.3, 1e-9, 'interior');
});

test('TPI is positive on a ridge and negative in a hollow', () => {
  const n = 21, z = new Float64Array(n * n);
  const c = (n - 1) / 2;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      z[j * n + i] = -Math.hypot(i - c, j - c);        // a cone
    }
  }
  const t = tpi(z, n, 3);
  ok(t[c * n + c] > 0, `peak read ${t[c * n + c]}`);
  const inverted = tpi(z.map(v => -v), n, 3);
  ok(inverted[c * n + c] < 0, 'an inverted cone should read as a pit');
});

test('flow collects in the channel and not on the flank', () => {
  const n = 24, z = vGrid(n);
  const f = flow(z, n);
  let channel = 0, flank = 0;
  for (let j = 0; j < n; j++) {
    channel += f[j * n + (n >> 1)];
    flank += f[j * n + 2];
  }
  ok(channel > flank * 5, `channel ${channel.toFixed(0)}, flank ${flank.toFixed(0)}`);
});

test('every cell drains at least itself, and none drains more than exists', () => {
  const n = 16, z = new Float64Array(n * n).map(() => Math.random());
  const f = flow(z, n);
  for (const v of f) ok(v >= 1, `a cell drained ${v}`);
  ok(Math.max(...f) <= n * n, 'a cell drained more cells than there are');
});

test('flat ground routes water nowhere', () => {
  const n = 10;
  const f = flow(new Float64Array(n * n), n);
  for (const v of f) close(v, 1, 1e-9);
});

test('the collected class goes to the channel, the exposed to the flank', () => {
  // The claim the module exists to support, and the one a figure shows.
  const n = 24, z = vGrid(n);
  const { cls } = classify(z, n, 2, { spacing: 1 });
  const mid = n >> 1;
  let chan = 0, flank = 0;
  for (let j = 4; j < n - 4; j++) {
    if (cls[j * n + mid] === 0) chan++;
    if (cls[j * n + 2] === 1) flank++;
  }
  ok(chan > (n - 8) * 0.6, `only ${chan} channel cells took the collected class`);
  ok(flank > (n - 8) * 0.6, `only ${flank} flank cells took the exposed class`);
});

test('classify returns one class per cell, all in range', () => {
  const n = 16;
  const { cls, strength } = classify(vGrid(n), n, 2, {});
  eq(cls.length, n * n);
  for (const k of cls) ok(k >= 0 && k < 2, `class ${k} out of range`);
  for (const v of strength) ok(v >= 0 && v <= 1, `confidence ${v} out of range`);
});

test('decisiveness narrows the undecided band without moving the boundary', () => {
  // Regression: decisiveness once changed 2 cells in 576 (a quantile
  // ignores powers). It must set the width of the undecided band.
  const n = 24, z = vGrid(n);
  const soft = classify(z, n, 2, { sharpness: 0.5, balance: 0.4 });
  const hard = classify(z, n, 2, { sharpness: 6, balance: 0.4 });
  let same = 0;
  for (let i = 0; i < n * n; i++) if (soft.cls[i] === hard.cls[i]) same++;
  eq(same, n * n, 'decisiveness moved the boundary');

  const band = (r) => r.strength.reduce((a, v) => a + (v < 0.25 ? 1 : 0), 0);
  ok(band(soft) > band(hard) * 2,
     `band did not narrow: ${band(soft)} cells soft vs ${band(hard)} hard`);
});

test('the panel can read what each cue is worth', () => {
  const total = (a) => a.reduce((t, c) => t + c.w, 0);
  close(total(cueWeights(0.4)), 1, 1e-9, 'weights do not sum to one');
  close(cueWeights(1).find((c) => c.cue === 'height').w, 1, 1e-9,
        'all of the weight should be height at 100%');
  close(cueWeights(0).find((c) => c.cue === 'height').w, 0, 1e-9,
        'none of it at 0%');
  close(classify(vGrid(8), 8, 2, { altitude: 0.25 }).weights[2].w, 0.25, 1e-9,
        'classify reports a different weight from the one it used');
});

test('flat terrain does not crash the rule', () => {
  const n = 12;
  const { cls } = classify(new Float64Array(n * n), n, 2, {});
  eq(cls.length, n * n);
});

test('the grid is sampled from the same height function that is drawn', () => {
  // Reading a different surface would place material by the shape of
  // something invisible.
  const n = 8, tile = 1.5;
  const h = (x, y) => x * 2 + y;
  const z = sampleGrid(n, tile, h, 0);
  const half = (n - 1) / 2;
  for (const [i, j] of [[0, 0], [3, 5], [7, 7]]) {
    close(z[j * n + i], h((i - half) * tile, (j - half) * tile), 1e-9,
          `cell ${i},${j}`);
  }
});


test('balance gives the share of the grid it was asked for', () => {
  // The control an environment artist actually wants: say how much, and
  // let the terrain decide where.
  const n = 32, z = vGrid(n);
  for (const want of [0.2, 0.35, 0.5, 0.65, 0.8]) {
    const { cls } = classify(z, n, 2, { balance: want });
    let c0 = 0;
    for (const k of cls) if (k === 0) c0++;
    const got = c0 / (n * n);
    ok(Math.abs(got - want) < 0.05,
       `asked for ${(want * 100).toFixed(0)}%, got ${(got * 100).toFixed(0)}%`);
  }
});

test('balance moves how much, not where', () => {
  // Shifting the threshold must not reshuffle the boundary: the cells the
  // first class holds at 30% have to be a subset of the ones it holds at
  // 60%, or the control would be repainting rather than rebalancing.
  const n = 32, z = vGrid(n);
  const few = classify(z, n, 2, { balance: 0.3 }).cls;
  const many = classify(z, n, 2, { balance: 0.6 }).cls;
  let escaped = 0;
  for (let i = 0; i < n * n; i++) {
    if (few[i] === 0 && many[i] !== 0) escaped++;
  }
  ok(escaped === 0, `${escaped} cells left the first class as it grew`);
});

test('flat terrain reports no confidence rather than false confidence', () => {
  // Constant maps: 0.5, not 0 (which handed one class the whole grid).
  const n = 16;
  const { strength } = classify(new Float64Array(n * n), n, 2, {});
  const mean = Array.from(strength).reduce((a, b) => a + b, 0) / (n * n);
  // Zero margin everywhere: nothing is decided.
  ok(mean < 0.05,
     `confidence on flat ground read ${(mean * 100).toFixed(0)}%, expected 0%`);
});

test('a hair of relief does not swing the rule to full strength', () => {
  // Regression: at zero relief one class took everything, a hundredth of
  // relief later the rule was at full strength. The share must hold.
  const n = 24;
  const flat = new Float64Array(n * n);
  const barely = new Float64Array(n * n);
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) barely[j * n + i] = 0.001 * i;
  }
  const share = (z) => {
    const { cls } = classify(z, n, 2, { balance: 0.5 });
    let c = 0;
    for (const k of cls) if (k === 0) c++;
    return c / (n * n);
  };
  ok(Math.abs(share(flat) - share(barely)) < 0.15,
     `${(share(flat) * 100).toFixed(0)}% became ${(share(barely) * 100).toFixed(0)}%`);
});


test('patch size makes material regions contiguous', () => {
  // Without it, two adjacent cells either side of the threshold make
  // opposite choices over a difference too small to mean anything, and
  // the result is a scatter of single tiles rather than regions.
  const n = 24, tile = 1;
  const h = (x, y) => Math.sin(x * 0.25) + Math.cos(y * 0.18) * 0.8;
  const z = sampleGrid(n, tile, h, 0, 4);

  const fragmentation = (coherence) => {
    const { cls } = classify(z, n, 2, { spacing: tile, balance: 0.3, coherence });
    let e = 0;
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n - 1; i++) if (cls[j * n + i] !== cls[j * n + i + 1]) e++;
    }
    for (let j = 0; j < n - 1; j++) {
      for (let i = 0; i < n; i++) if (cls[j * n + i] !== cls[(j + 1) * n + i]) e++;
    }
    return e;
  };

  // Isolated cells, not boundary length: the filter removes specks
  // without moving the boundary.
  const islands = (coherence) => {
    const { cls } = classify(z, n, 2, { spacing: tile, balance: 0.3, coherence });
    let lone = 0;
    for (let j = 1; j < n - 1; j++) {
      for (let i = 1; i < n - 1; i++) {
        const me = cls[j * n + i];
        let same = 0;
        for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          if (cls[(j + b) * n + i + a] === me) same++;
        }
        if (same === 0) lone++;
      }
    }
    return lone;
  };

  const loose = fragmentation(0);
  const tight = fragmentation(6);
  ok(tight < loose, `boundary did not simplify: ${loose} -> ${tight}`);
  ok(islands(6) <= islands(0),
     `isolated cells rose: ${islands(0)} -> ${islands(6)}`);
});

test('patch size does not change how much, only how clumped', () => {
  const n = 24, tile = 1;
  const h = (x, y) => Math.sin(x * 0.25) + Math.cos(y * 0.18) * 0.8;
  const z = sampleGrid(n, tile, h, 0, 4);
  for (const coherence of [0, 2, 4]) {
    const { cls } = classify(z, n, 2, { spacing: tile, balance: 0.3, coherence });
    let c0 = 0;
    for (const k of cls) if (k === 0) c0++;
    ok(Math.abs(c0 / (n * n) - 0.3) < 0.05,
       `coherence ${coherence} moved the share to ${(100 * c0 / (n * n)).toFixed(0)}%`);
  }
});

test('over-sampling resolves channels a single sample per cell steps over', () => {
  // Regression: at one sample per cell, channels narrower than a cell
  // vanished and classes looked scattered.
  const n = 16, tile = 1;
  // A narrow valley running down the middle, half a tile wide.
  const h = (x) => Math.min(1, Math.abs(x) * 4) + 0;
  const coarse = sampleGrid(n, tile, (x) => h(x), 0, 1);
  const fine = sampleGrid(n, tile, (x) => h(x), 0, 4);
  eq(fine.length, coarse.length * 16, 'over-sampling did not change the count');

  const rc = classify(coarse, n, 2, { spacing: tile, coherence: 0 });
  const rf = classify(fine, n, 2, { spacing: tile, coherence: 0 });
  // The fine version should find the valley: its flow map has a much
  // larger spread, because it resolves somewhere for water to collect.
  const spread = (a) => {
    const v = Array.from(a);
    const m = v.reduce((t, x) => t + x, 0) / v.length;
    return Math.sqrt(v.reduce((t, x) => t + (x - m) ** 2, 0) / v.length);
  };
  ok(spread(rf.maps.flow) > spread(rc.maps.flow),
     `fine ${spread(rf.maps.flow).toFixed(3)} did not beat `
     + `coarse ${spread(rc.maps.flow).toFixed(3)}`);
});


test('altitude puts material on the low ground and the high ground', () => {
  // The input that was missing. Without it a hollow at the top of a
  // mountain reads the same as a hollow at the bottom, which is not how
  // any landscape works and was visible as low ground not going green.
  const n = 28, tile = 1;
  const h = (x, y) => Math.sin(x * 0.22) * 1.2 + Math.cos(y * 0.17) * 0.9;
  const z = sampleGrid(n, tile, h, 0, 4);

  const bias = (altitude) => {
    const r = classify(z, n, 2, { spacing: tile, balance: 0.4, altitude });
    const e = r.maps.elevation;
    let lowFirst = 0, low = 0, highFirst = 0, high = 0;
    for (let i = 0; i < n * n; i++) {
      if (e[i] < 0.35) { low++; if (r.cls[i] === 0) lowFirst++; }
      if (e[i] > 0.65) { high++; if (r.cls[i] === 0) highFirst++; }
    }
    return [lowFirst / Math.max(low, 1), highFirst / Math.max(high, 1)];
  };

  const [lowOff, highOff] = bias(0);
  const [lowOn, highOn] = bias(0.6);
  ok(lowOn > lowOff, `low ground: ${lowOff.toFixed(2)} -> ${lowOn.toFixed(2)}`);
  ok(highOn < highOff, `high ground: ${highOff.toFixed(2)} -> ${highOn.toFixed(2)}`);
  ok(lowOn > 0.85 && highOn < 0.15,
     `altitude did not separate them: low ${lowOn.toFixed(2)}, high ${highOn.toFixed(2)}`);
});

test('confidence is continuous, so a blend width can act on it', () => {
  // Regression: with a balance set, strength was only ever two values, so
  // widening the blend switched every cell on at once.
  const n = 24, tile = 1;
  const h = (x, y) => Math.sin(x * 0.25) + Math.cos(y * 0.18) * 0.8;
  const z = sampleGrid(n, tile, h, 0, 4);
  const { strength } = classify(z, n, 2, { spacing: tile, balance: 0.3 });
  const distinct = new Set(Array.from(strength).map((v) => v.toFixed(2)));
  ok(distinct.size > 10,
     `only ${distinct.size} distinct confidence values; blending has nothing to grade`);
});

test('widening the blend reaches further from the boundary', () => {
  const n = 24, tile = 1;
  const h = (x, y) => Math.sin(x * 0.25) + Math.cos(y * 0.18) * 0.8;
  const z = sampleGrid(n, tile, h, 0, 4);
  const { strength } = classify(z, n, 2, { spacing: tile, balance: 0.3 });
  const within = (w) => Array.from(strength).filter((v) => v < w).length;
  ok(within(0.6) > within(0.2),
     `blend width did not widen the band: ${within(0.2)} -> ${within(0.6)}`);
  ok(within(0.2) > 0, 'nothing is ever close enough to the boundary to blend');
});


test('the requested share survives the majority filter', () => {
  // Regression: a majority filter shrank a 30% minority to 13%. The share
  // asked for must be the share given.
  const n = 28, tile = 1;
  const h = (x, y) => Math.sin(x * 0.22) * 1.2 + Math.cos(y * 0.17) * 0.9;
  const z = sampleGrid(n, tile, h, 0, 4);
  for (const coherence of [0, 3, 6]) {
    for (const want of [0.2, 0.3, 0.5]) {
      const { cls } = classify(z, n, 2, { spacing: tile, balance: want, coherence });
      let k0 = 0;
      for (const k of cls) if (k === 0) k0++;
      const got = k0 / (n * n);
      ok(Math.abs(got - want) < 0.06,
         `patch ${coherence}: asked ${(want * 100).toFixed(0)}%, `
         + `got ${(got * 100).toFixed(0)}%`);
    }
  }
});


test('a sediment record overrides inferred drainage', () => {
  // On generated terrain the erosion wrote down where material settled.
  // The rule should read that record rather than infer from the shape what
  // it would probably say.
  const n = 24, tile = 1;
  const h = (x, y) => Math.sin(x * 0.25) + Math.cos(y * 0.18) * 0.8;
  const z = sampleGrid(n, tile, h, 0, 4);
  // A record that deliberately disagrees with the drainage: a stripe.
  const sed = sampleGrid(n, tile, (x) => (Math.abs(x - 3) < 1.5 ? 1 : 0), 0, 4);

  const inferred = classify(z, n, 2, { spacing: tile, balance: 0.3, altitude: 0 });
  const recorded = classify(z, n, 2, { spacing: tile, balance: 0.3, altitude: 0,
                                       sediment: sed });
  eq(inferred.source, 'drainage');
  eq(recorded.source, 'sediment');

  const half = (n - 1) / 2;
  let hit = 0, total = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      if (Math.abs((i - half) * tile - 3) < 1.5) {
        total++;
        if (recorded.cls[j * n + i] === 0) hit++;
      }
    }
  }
  ok(hit / total > 0.9, `only ${hit}/${total} stripe cells took the collected class`);
});

test('without a record the rule falls back to drainage unchanged', () => {
  // Surveys and captures have no sediment map. They must behave exactly as
  // they did before the record existed.
  const n = 20, tile = 1;
  const h = (x, y) => Math.sin(x * 0.3) + Math.cos(y * 0.2);
  const z = sampleGrid(n, tile, h, 0, 4);
  const a = classify(z, n, 2, { spacing: tile, balance: 0.4 });
  const b = classify(z, n, 2, { spacing: tile, balance: 0.4, sediment: null });
  for (let i = 0; i < n * n; i++) {
    ok(a.cls[i] === b.cls[i], `cell ${i} differs with an explicit null`);
  }
  eq(a.source, 'drainage');
});

test('openness darkens hollows and leaves open ground alone', () => {
  // A bowl in the middle of a flat field: the middle must see less sky
  // than the rim, or the shading term is decorating rather than shading.
  const n = 64, z = new Float32Array(n * n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const d = Math.hypot(x - n / 2, y - n / 2);
      z[y * n + x] = d < 16 ? -Math.cos(d / 16 * Math.PI / 2) : 0;
    }
  }
  const o = openness(z, n, n, 6);
  const middle = o[(n / 2) * n + n / 2];
  const corner = o[2 * n + 2];
  ok(middle < corner - 0.1,
     `hollow ${middle.toFixed(2)} not darker than open ground ${corner.toFixed(2)}`);
  for (const v of o) ok(v >= 0 && v <= 1, 'openness left 0..1');
});

test('openness of flat ground is uniform', () => {
  const n = 16, z = new Float32Array(n * n).fill(0.3);
  const o = openness(z, n, n, 3);
  for (const v of o) close(v, 0.5, 1e-6, 'flat ground should read as neutral');
});

test('terrain: same profile and seed, same ground; another seed, other ground', () => {
  const a = generateTerrain({ size: 32, seed: 1, profile: 'desert' });
  const b = generateTerrain({ size: 32, seed: 1, profile: 'desert' });
  const c = generateTerrain({ size: 32, seed: 2, profile: 'desert' });
  let same = true, diff = 0;
  for (let i = 0; i < a.z.length; i++) {
    if (a.z[i] !== b.z[i]) same = false;
    diff += Math.abs(a.z[i] - c.z[i]);
  }
  ok(same, 'one seed gave two terrains');
  ok(diff / a.z.length > 0.02, 'two seeds gave the same terrain');
});

test('terrain: every profile comes back normalised, sediment included', () => {
  for (const name of Object.keys(TERRAIN_PROFILES)) {
    const r = generateTerrain({ size: 24, seed: 0, profile: name });
    let lo = Infinity, hi = -Infinity;
    for (const v of r.z) { if (v < lo) lo = v; if (v > hi) hi = v; }
    close(lo, 0, 1e-12, `${name} low`);
    close(hi, 1, 1e-12, `${name} high`);
    for (const v of r.sediment) ok(v >= 0 && v <= 1, `${name} sediment left 0..1`);
  }
});

test('terrain: an unknown profile is refused by name', () => {
  let msg = '';
  try { generateTerrain({ size: 16, profile: 'alps' }); } catch (e) { msg = e.message; }
  ok(msg.includes('alps') && msg.includes('canyon'),
     'the error should name what was asked for and what exists');
});

test('every preset names real controls, with values they accept', () => {
  // views.json is edited by hand. A misspelt id would be skipped with a
  // console warning nobody reads, and a value outside a slider's range is
  // silently clamped - so a preset would quietly not be what it says.
  const here = new URL('.', import.meta.url);
  const html = readFileSync(new URL('../web/index.html', here), 'utf8');
  const presets = JSON.parse(readFileSync(new URL('../web/views.json', here), 'utf8'));
  for (const [name, p] of Object.entries(presets)) {
    if (name.startsWith('_')) continue;
    for (const [k, v] of Object.entries(p)) {
      // Keys about the preset itself (viewer.js PRESET_META), not controls.
      if (['label', 'short', 'research', 'chapter', 'story', 'caption', 'camera'].includes(k)) continue;
      if (k === 'view') {
        ok(html.includes(`id="${v}"`), `${name}: no camera button '${v}'`);
        continue;
      }
      const m = new RegExp(`<(input|select)[^>]*id="${k}"[^>]*>`).exec(html);
      ok(m, `${name}: no control '${k}'`);
      if (!m || v === 'grid' || typeof v !== 'number') continue;
      const lo = /min="([^"]+)"/.exec(m[0]), hi = /max="([^"]+)"/.exec(m[0]);
      if (lo) ok(v >= +lo[1], `${name}: ${k} ${v} below ${lo[1]}`);
      if (hi) ok(v <= +hi[1], `${name}: ${k} ${v} above ${hi[1]}`);
    }
  }
});

// A graphics card in three numbers: fixed cost, cost of the pixels at full
// resolution, cost per tile of detail distance (ms).
function settle([fixed, pixels, detail], seconds = 30, user = 6, extra = () => 0) {
  const q = new Quality();
  let base = user, low = 1, blurred = 0, moves = 0, late = 0;
  for (let t = 0; t < seconds * 1000;) {
    const dt = Math.max(16.7, fixed + pixels * q.scale ** 2 + detail * base + extra(t)), was = [q.scale, base];
    base = q.step(dt, base, user).base;
    t += dt;
    low = Math.min(low, q.scale);
    if (q.scale < 0.99) blurred += dt / 1000;
    if (was[0] !== q.scale || was[1] !== base) { moves++; if (t > 0.6 * seconds * 1000) late++; }
  }
  return { q, base, low, blurred, moves, late, ms: fixed + pixels * q.scale ** 2 + detail * base };
}
test('auto quality keeps the picture sharp when pixels are not what costs', () => {
  const r = settle([12, 4, 6]);              // 52 ms, a twelfth of it pixels
  ok(r.q.scale === 1, `ends at scale ${r.q.scale}`);
  ok(r.blurred < 2 && r.low >= 0.79, `blurred for ${r.blurred.toFixed(1)} s, down to ${r.low}`);
  ok(r.base < 6 && r.ms < 35, `detail ${r.base}, ${r.ms.toFixed(1)} ms`);
});
test('auto quality lowers the resolution when pixels are what costs', () => {
  const r = settle([4, 60, 0.5]);
  ok(r.q.scale < 0.8 && r.ms < 36, `scale ${r.q.scale.toFixed(2)}, ${r.ms.toFixed(1)} ms`);
  eq(r.base, 6, 'detail given up as well');
});
test('auto quality is not fooled by a load that ends while it measures', () => {
  // 60 ms more at first, gone within two seconds: any cut seems to pay then.
  const r = settle([12, 4, 6], 30, 6, (t) => Math.max(0, 60 - 0.03 * t));
  ok(r.q.scale === 1 && r.ms < 35, `scale ${r.q.scale}, ${r.ms.toFixed(1)} ms`);
});
test('auto quality leaves a fast card alone and does not hunt on a slow one', () => {
  const fast = settle([3, 6, 1]);
  eq(fast.moves, 0); eq(fast.base, 6);
  for (const card of [[12, 4, 6], [4, 60, 0.5], [10, 20, 4], [18, 8, 2]]) {
    const r = settle(card, 40);
    ok(r.late <= 4, `${card}: still moving, ${r.late} times in the last 16 s`);
  }
  const hopeless = settle([90, 30, 4]);
  ok(hopeless.q.scale <= 0.65 && hopeless.base === 3, `gives up too little: ${hopeless.q.scale} ${hopeless.base}`);
});

test('the demo camera passes its keys, holds on repeats, never overshoots', () => {
  const ts = [0, 1, 2, 3, 4], vs = [0, 10, 10, 30, 31];
  ts.forEach((t, i) => ok(Math.abs(monotone(ts, vs, t) - vs[i]) < 1e-9, `misses key ${i}`));
  for (let t = 1; t <= 2; t += 0.05) ok(Math.abs(monotone(ts, vs, t) - 10) < 1e-9, 'a hold drifts');
  let prev = -Infinity;
  for (let t = -1; t <= 5; t += 0.01) {
    const v = monotone(ts, vs, t);
    ok(v >= prev - 1e-9 && v >= 0 && v <= 31, `not monotone at ${t.toFixed(2)}`);
    prev = v;
  }
  eq(monotone([2], [7], 5), 7);
});

test('the film camera path smooths without lag or overshoot', () => {
  // A step: centred, so it neither leads nor lags, and stays within its ends.
  const v = Array.from({ length: 41 }, (_, i) => (i < 20 ? 0 : 1));
  const w = smooth(v, 4);
  ok(Math.abs(w[20] - 0.5) < 0.1 && w[0] === 0 && w[40] === 1, `step ${w[0]} ${w[20]} ${w[40]}`);
  ok(w.every((x, i) => x >= 0 && x <= 1 && (i === 0 || x >= w[i - 1])), 'not monotone');
  const c = smooth(new Array(9).fill(2.5), 3);
  ok(c.every((x) => Math.abs(x - 2.5) < 1e-12), 'a constant changed');
});

test('a material\'s formula carries the weights the rule scores with', () => {
  // At altitude 0.4: the shape terms at 0.6 of their weight, height at 0.4.
  eq(scoreText('collected', 0.4), '.36 sediment  +  .24 hollow  +  .40 low ground');
  for (const p of RULE.classes['3']) {
    const sum = scoreText(p, 0.4).match(/\.\d+/g).reduce((s, v) => s + +v, 0);
    ok(Math.abs(sum - 1) < 0.011, `${p}: weights add to ${sum}`);
  }
  const { depth, reach } = barFalloff(6);
  ok(Math.abs(depth - 0.3) < 1e-9 && Math.abs(reach - 2.4) < 1e-9, `bar falloffs ${depth} ${reach}`);
});

test('the demo plan names real presets, controls, tabs and photos', () => {
  // film.js is edited by hand, like views.json; a wrong id would only show
  // as a step that does nothing in the middle of a recording.
  const here = new URL('.', import.meta.url);
  const html = readFileSync(new URL('../web/index.html', here), 'utf8');
  const presets = JSON.parse(readFileSync(new URL('../web/views.json', here), 'utf8'));
  // The share sliders are made per material when a tileset loads (classshareN).
  const control = (k) => ok(/^classshare\d$/.test(k) || new RegExp(`<(input|select)[^>]*id="${k}"`).test(html),
    `no control '${k}'`);
  let at = 0;
  for (const s of SHOTS) {
    ok(presets[s.preset], `no preset '${s.preset}'`);
    ok(existsSync(new URL(`../web/data/${s.world}.json`, here)), `no tileset '${s.world}'`);
    Object.keys(s.set || {}).forEach(control);
    eq(s.from, at, 'shots leave a gap');
    at = s.to;
    let t = -Infinity;
    for (const k of s.cam) {
      ok(k.t > t && k.t >= s.from && k.t <= s.to, `camera key at ${k.t} out of order or outside its shot`);
      ok(['tile', 'water', 'water2', 'mid', 'centre'].includes(k.at)
         || (Array.isArray(k.at) && k.at.length === 2 && k.at.every(Number.isFinite)), `unknown anchor '${k.at}'`);
      ok(k.d > 0 && k.el > 0 && k.el < 90, `camera key at ${k.t}: distance or elevation`);
      t = k.t;
    }
  }
  ok(at >= END, 'the last shot ends before the film');
  let t = -Infinity;
  const tabs = [...html.matchAll(/<details[^>]*data-side[^>]*>\s*<summary[^>]*>([^<]+)</g)]
    .map((m) => m[1].trim().replace('debug views', 'debug'));
  for (const e of EVENTS) {
    ok(e.t >= t && e.t <= END, `event at ${e.t} out of order`);
    t = e.t;
    Object.keys(e.set || {}).forEach(control);
    for (const w of e.tween ? [].concat(e.tween) : []) control(w.id);
    if (e.scrollTo) control(e.scrollTo.id);
    if (e.hl) control(e.hl);
    if (e.tab) ok(tabs.includes(e.tab), `no sidebar page '${e.tab}' (have ${tabs})`);
    if (e.card) ok(CARDS[e.card], `no card '${e.card}'`);
    for (const k of [...Object.keys(e.mark || {}), ...(e.unmark || [])]) ok(MARKS.includes(k), `no mark '${k}'`);
    if (e.see) ok(html.includes(`id="${e.see}"`), `nothing in the panel called '${e.see}'`);
    for (const l of e.mark?.piece?.links || []) ok(existsSync(new URL(`../web/media/demo/${l.img}.jpg`, here)), `no photo ${l.img}`);
  }
});

test('the terrain window shows every profile exactly once', () => {
  // Three crisp profiles once sat in the table for a week without a place
  // in the window, generated by nothing. This keeps the two in step.
  const shown = TERRAIN_GROUPS.flatMap((g) => g.profiles);
  const all = Object.keys(TERRAIN_PROFILES);
  eq(shown.slice().sort(), all.slice().sort(), 'window and profile table differ');
  eq(new Set(shown).size, shown.length, 'a profile appears twice');
});

test('the starter tileset is a valid Wang set whose shared edges match', () => {
  const { buffer, manifest } = starterTileset();
  eq(manifest.tiles.length, 32, 'two materials of 16 tiles');
  eq(buffer.byteLength, manifest.total * 32, 'buffer size');
  const f32 = new Float32Array(buffer), u8 = new Uint8Array(buffer);
  const half = manifest.size / 2;
  // Mean colour of the strip along one edge, away from the corners.
  const strip = (t, side) => {
    const acc = [0, 0, 0];
    let n = 0;
    for (let k = t.start; k < t.start + t.count; k++) {
      const x = f32[k * 8], y = f32[k * 8 + 1];
      const along = side === 'e' || side === 'w' ? y : x;
      const across = side === 'e' ? x : side === 'w' ? -x : side === 'n' ? y : -y;
      if (across < half * 0.85 || Math.abs(along) > half * 0.5) continue;
      for (let c = 0; c < 3; c++) acc[c] += u8[k * 32 + 24 + c];
      n++;
    }
    return acc.map((v) => v / n);
  };
  for (const cls of [0, 1]) {
    const ts = manifest.tiles.filter((t) => t.class === cls);
    for (const code of [0, 1]) {
      const east = ts.filter((t) => t.e === code).map((t) => strip(t, 'e'));
      const west = ts.filter((t) => t.w === code).map((t) => strip(t, 'w'));
      const mean = (a) => [0, 1, 2].map((c) => a.reduce((s, v) => s + v[c], 0) / a.length);
      const d = Math.max(...mean(east).map((v, c) => Math.abs(v - mean(west)[c])));
      ok(d < 6, `class ${cls} colour ${code}: east and west edges differ by ${d.toFixed(1)}`);
    }
  }
});

// ------------------------------------------------------------------ decals

test('decals: spaced out, never the same one nearby, plain layout untouched', () => {
  // 18 plain tiles, one copy each, 6 decals taken in turn (as decals.py does).
  const tiles = [];
  for (let k = 0; k < 18; k++) tiles.push({ class: 0 });
  for (let k = 0; k < 18; k++) tiles.push({ class: 0, base: k, decal: k % 6 });
  const v = decalVariants(tiles);
  eq(v.size, 18, 'every plain tile has its copy');
  ok(decalVariants([{ class: 0 }, { class: 1 }]) === null, 'no copies, no map');
  const N = 48, S = 5;
  const laid = Array.from({ length: N * N }, (_, k) => (k * 7) % 18);
  const before = laid.slice();
  const placed = placeDecals((k) => laid[k], N, v, S, 3);
  eq(laid, before, 'placing only reports, it does not touch the layout');
  ok(placed.length > 0, 'nothing placed');
  ok(placed.length <= Math.ceil(N / S) ** 2, 'more than one per block');
  for (const p of placed) eq(tiles[p.tile].base, laid[p.cell], 'a copy of another tile');
  for (let a = 0; a < placed.length; a++) {
    for (let b = a + 1; b < placed.length; b++) {
      const p = placed[a], q = placed[b];
      if (p.decal !== q.decal) continue;
      const di = Math.abs((p.cell % N) - (q.cell % N));
      const dj = Math.abs(Math.floor(p.cell / N) - Math.floor(q.cell / N));
      ok(di >= 2 * S || dj >= 2 * S, `decal ${p.decal} twice within ${2 * S} tiles`);
    }
  }
  eq(placeDecals((k) => laid[k], N, v, S, 3), placed, 'same seed, same decals');
  ok(placeDecals((k) => laid[k], N, v, 12, 3).length < placed.length,
     'wider spacing should place fewer');
  eq(placeDecals((k) => laid[k], N, null, S, 3), [], 'no copies, nothing placed');
});

test('decals following the terrain: fewer in the open, neighbours alike', () => {
  const tiles = [];
  for (let k = 0; k < 18; k++) tiles.push({ class: 0 });
  for (let k = 0; k < 18; k++) for (let c = 0; c < 2; c++) {
    tiles.push({ class: 0, base: k, decal: (k * 2 + c) % 10 });
  }
  const v = decalVariants(tiles);
  const N = 96, S = 4;
  const laid = Array.from({ length: N * N }, (_, k) => (k * 7) % 18);
  const plain = placeDecals((k) => laid[k], N, v, S, 5);
  const open = placeDecals((k) => laid[k], N, v, S, 5, { weight: () => 0 });
  const edge = placeDecals((k) => laid[k], N, v, S, 5, { weight: () => 1 });
  ok(open.length < 0.4 * plain.length, `open ground kept ${open.length} of ${plain.length}`);
  ok(edge.length > 0.8 * plain.length, `full weight kept ${edge.length} of ${plain.length}`);
  // The weight picks where in a block: the left half wins when it is weighted.
  const left = placeDecals((k) => laid[k], N, v, S, 5,
                           { weight: (k) => ((k % N) % S < S / 2 ? 1 : 0) });
  const inLeft = left.filter((p) => (p.cell % N) % S < S / 2).length;
  ok(inLeft > 0.8 * left.length, `only ${inLeft} of ${left.length} on the weighted side`);
  // Grouped: next-door decals are nearer in colour order than at random.
  const gap = (list) => {
    let sum = 0, n = 0;
    for (const p of list) for (const q of list) {
      if (p === q) continue;
      const d = Math.hypot((p.cell % N) - (q.cell % N),
                           Math.floor(p.cell / N) - Math.floor(q.cell / N));
      if (d <= 2.5 * S) { sum += Math.abs(p.decal - q.decal); n++; }
    }
    return sum / Math.max(n, 1);
  };
  const grouped = placeDecals((k) => laid[k], N, v, S, 5, { groups: true });
  ok(gap(grouped) < gap(plain), `grouped ${gap(grouped).toFixed(2)} vs ${gap(plain).toFixed(2)}`);
  for (const list of [grouped, edge]) {
    for (let a = 0; a < list.length; a++) for (let b = a + 1; b < list.length; b++) {
      const p = list[a], q = list[b];
      if (p.decal !== q.decal) continue;
      ok(Math.abs((p.cell % N) - (q.cell % N)) >= 2 * S
         || Math.abs(Math.floor(p.cell / N) - Math.floor(q.cell / N)) >= 2 * S,
         'the same decal twice nearby');
    }
  }
});

// ------------------------------------------------------------------ frames.js

test('a centre turns only as far as its material allows', () => {
  const deg = (q) => q / TURN_STEPS * 360;
  const off = (d, to) => Math.abs(((d - to) % 360 + 540) % 360 - 180);
  const any = [], ripple = [], lit = [];
  for (let i = 0; i < 40; i++) for (let j = 0; j < 40; j++) {
    any.push(deg(pickTurn({ any: true }, i, j, 3)));
    ripple.push(deg(pickTurn({ any: false, half: true, spread: 10 }, i, j, 3)));
    lit.push(deg(pickTurn({ any: false, half: false, spread: 10 }, i, j, 3)));
  }
  ok(ripple.every((d) => Math.min(off(d, 0), off(d, 180)) <= 10.8), 'a ripple turned too far');
  ok(ripple.some((d) => off(d, 180) <= 10.8) && ripple.some((d) => off(d, 0) <= 10.8),
     'ripples never half turned');
  ok(lit.every((d) => off(d, 0) <= 10.8), 'a lopsided texture was half turned');
  const quarters = [0, 0, 0, 0];
  for (const d of any) quarters[Math.floor(d / 90) % 4]++;
  ok(Math.min(...quarters) > any.length / 6, `turns bunched: ${quarters}`);
  eq(pickTurn({ any: true }, 5, 7, 3), pickTurn({ any: true }, 5, 7, 3), 'not repeatable');
  const [c, s] = turnCosSin(TURN_STEPS / 4);
  close(c, 0, 1e-12); close(s, 1, 1e-12);
});

test('cells pick centres from their own pool, not their neighbours\'', () => {
  const centres = [{ class: 0 }, { class: 1 }, { class: 0 }, { class: 0, base: 0 }, { class: 1 }];
  eq(poolsByClass(centres, 2), [[0, 2], [1, 4]], 'decal copies are not picked');
  for (let i = 0; i < 30; i++) {
    const avoid = [0];
    ok(pickCentre([0, 2], i, 1, 9, avoid) === 2, 'took the neighbour\'s centre');
  }
  ok(pickCentre([0], 3, 3, 9, [0]) === 0, 'a pool of one must still give one');
  eq(pickCentre([], 1, 1, 1), -1);
  const seen = new Set();
  for (let i = 0; i < 50; i++) seen.add(pickCentre([0, 2, 5, 7], i, 2 * i, 4));
  eq(seen.size, 4, 'some centres never picked');
  ok(cellHash(1, 2, 3) !== cellHash(1, 2, 3, 1), 'salt ignored');
});

test('frame and centre share the ring, and a tuft stays whole', () => {
  for (const r of [0.30, 0.40, 0.45, 0.50, 0.60]) {
    close(centreShare(r, 0.45, 0.075) + (1 - centreShare(r, 0.45, 0.075)), 1, 1e-12);
  }
  close(centreShare(0.45, 0.45, 0.075), 0.5, 1e-12);
  eq(centreShare(0.30, 0.45, 0.075), 1); eq(centreShare(0.60, 0.45, 0.075), 0);
  ok(centreShare(0.43, 0.45, 0.075) > 0.6, 'not sharpened');
  const flat = keepChance(0.2, 0), tall = keepChance(0.2, 1);
  close(flat, 0.2, 1e-12);
  ok(tall > 0.6, `a tall splat kept only ${tall}`);
});

test('a rounded-square centre: its norm, and quarter turns only', () => {
  close(ringNorm(0.3, 0.4), 0.5, 1e-12);
  close(ringNorm(0.5, 0, 6), 0.5, 1e-12);
  close(ringNorm(0.5, 0.5, 6), 0.5 * 2 ** (1 / 6), 1e-12);
  ok(ringNorm(0.5, 0.5, 6) < Math.hypot(0.5, 0.5), 'not squarer than a disc');
  const seen = new Set();
  for (let i = 0; i < 40; i++) seen.add(pickTurn({ any: true }, i, 3, 7, 2, true));
  eq([...seen].sort((a, b) => a - b).join(), '0,64,128,192');
  const dir = new Set();
  for (let i = 0; i < 40; i++) dir.add(pickTurn({ any: false, half: true, spread: 9 }, i, 3, 7, 2, true));
  eq([...dir].sort((a, b) => a - b).join(), '0,128');
});

test('blend by spot: each spot one material, the two sides complementary', () => {
  for (const w of [0, 0.2, 0.4, 0.5, 0.55, 0.8, 1]) close(spotShare(w) + spotShare(1 - w), 1, 1e-12);
  eq(spotShare(0.3), 0); eq(spotShare(0.7), 1);       // outside the strip: one material
  close(spotShare(0.5), 0.5, 1e-12);
  ok(spotShare(0.45, 1) > spotShare(0.45, 0) + 0.2, 'a tall splat keeps no more of its chance');
});

test('blend width: 0 is the narrow strip, wider dissolves further and still complements', () => {
  eq(spotSharpness(0), SPOT_SHARP);
  const sharp = spotSharpness(1);
  ok(sharp < SPOT_SHARP && sharp > 1, `sharpness ${sharp}`);
  eq(spotShare(0.3), 0);
  ok(spotShare(0.3, 0, sharp) > 0.02, 'a wide blend keeps none of a material past the narrow strip');
  for (const w of [0, 0.2, 0.4, 0.5, 0.8, 1]) close(spotShare(w, 0, sharp) + spotShare(1 - w, 0, sharp), 1, 1e-12);
  // A field that reaches only into a wide strip: drawn with it, not without.
  const field = new Float32Array(49).fill(0.3);
  ok(!fieldReaches(field) && fieldReaches(field, SPOT_WARP, sharp), 'the wider strip draws further cells');
});

test('the height line wanders: none at 0, bounded, seeded, and it moves the line', () => {
  const n = 24;
  ok(wanderField(n, 0, 3).every((v) => v === 0), 'something at 0');
  const w = wanderField(n, 0.6, 3, 8);
  ok(Math.max(...w) <= 0.3 && Math.min(...w) >= -0.3, 'beyond amount/2');
  ok(Math.max(...w) - Math.min(...w) > 0.15, 'barely moves');
  eq(wanderField(n, 0.6, 3, 8).join(), w.join(), 'not seeded');
  ok(wanderField(n, 0.6, 4, 8).join() !== w.join(), 'the seed ignored');
  // A plain slope, by height only: one straight line, unless it wanders.
  const over = 2, m = n * over, z = new Float64Array(m * m);
  for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) z[j * m + i] = i / m;
  const opts = { altitude: 1, coherence: 0, balance: 0.5 };
  const flat = classify(z, n, 2, opts).cls;
  const moved = classify(z, n, 2, { ...opts, heightShift: wanderField(n, 1, 3, 8) }).cls;
  const changed = flat.reduce((t, v, k) => t + (v !== moved[k]), 0);
  ok(changed > n && changed < n * n / 2, `cells changed: ${changed}`);
});

test('tones meet: near another material, the centres nearest its tone', () => {
  const tone = (k) => [0.1, 0.9, 0.5, 0.3, 0.7, 0.2][k];   // towards the other
  const pool = [0, 1, 2, 3, 4, 5];
  eq(gradedPool(pool, tone, 1).join(), '1,4,2');
  eq(gradedPool(pool, tone, 2).join(), '1,4,2,3,5');
  eq(gradedPool(pool, tone, 3), pool);
  eq(gradedPool([7], tone, 1).join(), '7');
  const at = (i, j) => (i < 0 || j < 0 || i >= 6 || j >= 6 ? -1 : i < 3 ? 0 : 1);
  eq(partnerClass(at, 1, 0, 2), 1); eq(partnerClass(at, 0, 0, 2), -1);
});

test('blend by spot: neighbours\' materials, as far in as out', () => {
  // Material 0 on the left (i < 4), 1 on the right, 2 in one cell at (6, 6)
  // and a corner of three at (4, 0): 2 below-right of the boundary.
  const n = 8;
  const at = (i, j) => (i < 0 || j < 0 || i >= n || j >= n ? -1
    : (i === 6 && j === 6) || (i === 4 && j === 0) ? 2 : i < 4 ? 0 : 1);
  eq(partnerClass(at, 3, 2), 1); eq(partnerClass(at, 1, 1), -1);
  // The two sides of a boundary read complementary values at a point.
  const a = spotField(at, 3, 3, 0), b = spotField(at, 4, 3, 1);
  for (const [x, y] of [[0.9, 0.3], [1.0, 0.5], [1.3, 0.8], [1.6, -0.2]]) {
    close(fieldAt(a, x, y) + fieldAt(b, x - 1, y), 1, 1e-6);
  }
  close(fieldAt(a, 1, 0.5), 0.5, 1e-6);            // the boundary on the edge
  close(fieldAt(a, 0.5, 0.5), 1, 1e-6); close(fieldAt(a, 1.5, 0.5), 0, 1e-6);
  eq(spotDraws(at, 3, 3).map((d) => d.cls).join(), '0,1', 'both sides reach across');
  eq(spotDraws(at, 4, 3).map((d) => d.cls).join(), '1,0');
  eq(spotDraws(at, 1, 3).length, 1, 'blends too far from the boundary');
  ok(SPOT_WARP < 1, 'the field only reaches one cell out');
  // Where three meet, each draws every one that reaches it.
  eq(spotDraws(at, 3, 0).map((d) => d.cls).join(), '0,1,2');
  // A lone cell keeps a patch of its own around its middle.
  const lone = spotField(at, 6, 6, 2);
  close(fieldAt(lone, 0.5, 0.5), 1, 1e-6);
  close(fieldAt(lone, 0.5, 1.0), 0.5, 1e-6);
  ok(fieldAt(lone, 0.95, 0.95) < 0.5, 'its corners go to the neighbours');
  ok(fieldReaches(spotField(at, 6, 5, 2)), 'the lone cell reaches into the one below');
});

test('the ground height and the ring\'s colours come from the splats', () => {
  const n = 4000, pos = new Float32Array(3 * n), col = new Uint8Array(4 * n);
  for (let i = 0; i < n; i++) {
    const a = (i / n) * 2 * Math.PI, r = 0.45;
    pos[3 * i] = r * Math.cos(a); pos[3 * i + 1] = r * Math.sin(a);
    pos[3 * i + 2] = i % 10 === 0 ? 0.3 : 0.0;            // one in ten a tuft
    col[4 * i] = pos[3 * i] > 0 ? 200 : 100; col[4 * i + 1] = 120;
    col[4 * i + 2] = i % 10 === 0 ? 0 : 80; col[4 * i + 3] = 255;
  }
  close(groundLevel(pos, 0, n), 0, 1e-9);
  const prof = ringProfile(pos, col, 0, n, 0.45, 0.05, 0, 0.03, 16);
  close(prof[0], 200 / 255, 1e-6);                         // east is bright
  close(prof[3 * 8], 100 / 255, 1e-6);                     // west is dark
  close(prof[2], 80 / 255, 1e-6);                          // tufts left out
});

test('a turned centre is tinted to meet its frame along the ring', () => {
  const n = 16, F = new Float32Array(48), C = new Float32Array(48);
  for (let k = 0; k < n; k++) {
    const phi = (k + 0.5) / n * 2 * Math.PI;
    F[3 * k] = 0.5 + 0.04 * Math.cos(phi); F[3 * k + 1] = 0.5; F[3 * k + 2] = 0.4;
    C[3 * k] = 0.46 + 0.03 * Math.sin(phi); C[3 * k + 1] = 0.5; C[3 * k + 2] = 0.44;
  }
  for (const q of [0, 64, 101]) {
    const t = toneTerms(F, C, q);
    for (let k = 0; k < n; k++) {
      const phi = (k + 0.5) / n * 2 * Math.PI;
      // The centre's own angle under this tile angle, before its turn.
      const own = phi - q / TURN_STEPS * 2 * Math.PI;
      const want = 0.5 + 0.04 * Math.cos(phi) - (0.46 + 0.03 * Math.sin(own));
      close(toneAt(t, 1, phi)[0], want, 0.006, `turn ${q}, sector ${k}`);
      close(toneAt(t, 1, phi)[2], -0.04, 1e-6);
    }
    close(toneAt(t, 0, 1.0)[0], 0.04, 1e-6, 'the middle takes the mean difference');
  }
  ok(toneAt(toneTerms(F.map(() => 1), C, 0), 1, 0)[0] <= 0.12, 'not capped');
});

wtest('a turned centre is sorted along the view turned back', async () => {
  const w = await loadWorker();
  const { pos, patches } = scene(6000, 2);
  await w.send({ type: 'init', positions: pos.buffer.slice(0), patches });
  const fwd = [0.6, 0.8, 0], a = 0.7, c = Math.cos(a), s = Math.sin(a);
  const p = patches[1];
  const r = await w.send({ type: 'sort', forward: fwd, eye: [0, 0, 0],
                           spins: [{ start: p.start, count: p.count, c, s, key: 'k' }] });
  eq(r.keys, ['k']);
  eq(r.offsets, [0]);
  // How many come before each patch's middle: a frame's back part.
  const behind = new Uint32Array(r.behind), live = new Uint32Array(r.order);
  patches.forEach((q, j) => {
    let want = 0;
    for (let i = q.start; i < q.start + q.count; i++) {
      if (pos[3 * i] * fwd[0] + pos[3 * i + 1] * fwd[1] > 0) want++;
    }
    eq(behind[j], want, `patch ${j}`);
    for (let k = q.start; k < q.start + behind[j]; k++) {
      const i = live[k];
      ok(pos[3 * i] * fwd[0] + pos[3 * i + 1] * fwd[1] > -1e-3, 'a front splat in the back part');
    }
  });
  const spun = new Uint32Array(r.spun);
  eq(spun.length, p.count);
  // The patch turned by a, seen along fwd: depth of the turned position.
  const depth = (i) => (c * pos[3 * i] - s * pos[3 * i + 1]) * fwd[0]
                     + (s * pos[3 * i] + c * pos[3 * i + 1]) * fwd[1];
  let prev = Infinity, bad = 0;
  for (const i of spun) { const d = depth(i); if (d > prev + 1e-4) bad++; prev = d; }
  eq(bad, 0, 'not far to near once turned');
  const g = await w.send({ type: 'mergeGroups', forward: fwd, eye: [0, 0, 0], seq: 1,
    groups: [[{ start: p.start, count: p.count, shift: 0, spin: [c, s] }]] });
  const order = new Uint32Array(g.orders[0]);
  prev = Infinity; bad = 0;
  for (const v of order) { const d = depth(unpackIndex(v)); if (d > prev + 1e-4) bad++; prev = d; }
  eq(bad, 0, 'a merged turned centre is out of order');
});

// ------------------------------------------------------------------ report

for (const [name, fn] of workerTests) {
  try { await fn(); passed++; }
  catch (e) { failures.push([name, e.message]); }
}

for (const [name, msg] of failures) console.log(`FAIL  ${name}\n      ${msg}`);
console.log(`\n${passed} passed, ${failures.length} failed`);
process.exit(failures.length ? 1 : 0);

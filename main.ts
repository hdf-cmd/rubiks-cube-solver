// Rubik's Cube solver: Kociemba two-phase algorithm, implemented from scratch.
// Phase 1 drives the cube into the G1 subgroup (orientations fixed, slice edges
// in the slice) with IDA* over twist/flip/slice coordinates. Phase 2 finishes
// inside G1 over corner/UD-edge/slice-edge permutation coordinates, guided by
// pair pruning tables and a depth-8 pattern database of exact phase-2
// distances. Phase-1 solutions are streamed by increasing length and each is
// paired with a phase-2 search bounded by the best total so far, with
// same-face merging at the junction; interior phase-1 nodes are also pruned
// by phase-2-aware bounds (cornerReach and an edge-side reach table), and
// children 6-8 moves from G1 are pruned by an exact phase-1 distance table
// (BFS to depth 8, stored by UD-axis symmetry orbit). Six variants are tried:
// all three choices of phase-1 axis by whole-cube rotation conjugation, each
// on the cube and on its inverse. Resumable exact-length searches screen every
// variant to phase-1 length 11, then shared node pools deepen lengths 12-16
// on the hardest cubes, re-ranked each round by leaf bounds. All tables are
// startup from the cubie model. Search is budgeted by node counts only,
// never by the clock, so output is deterministic across runs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cubie model
// Faces U R F D L B = 0..5. Corners URF UFL ULB UBR DFR DLF DBL DRB = 0..7.
// Edges UR UF UL UB DR DF DL DB FR FL BL BR = 0..11.
const FACES = 'URFDLB';
const fIdx = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fIdx('U', 9), fIdx('R', 1), fIdx('F', 3)], [fIdx('U', 7), fIdx('F', 1), fIdx('L', 3)],
  [fIdx('U', 1), fIdx('L', 1), fIdx('B', 3)], [fIdx('U', 3), fIdx('B', 1), fIdx('R', 3)],
  [fIdx('D', 3), fIdx('F', 9), fIdx('R', 7)], [fIdx('D', 1), fIdx('L', 9), fIdx('F', 7)],
  [fIdx('D', 7), fIdx('B', 9), fIdx('L', 7)], [fIdx('D', 9), fIdx('R', 9), fIdx('B', 7)],
];
const EDGE_FACELET = [
  [fIdx('U', 6), fIdx('R', 2)], [fIdx('U', 8), fIdx('F', 2)], [fIdx('U', 4), fIdx('L', 2)], [fIdx('U', 2), fIdx('B', 2)],
  [fIdx('D', 6), fIdx('R', 8)], [fIdx('D', 2), fIdx('F', 8)], [fIdx('D', 4), fIdx('L', 8)], [fIdx('D', 8), fIdx('B', 8)],
  [fIdx('F', 6), fIdx('R', 4)], [fIdx('F', 4), fIdx('L', 6)], [fIdx('B', 6), fIdx('L', 4)], [fIdx('B', 4), fIdx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// The six clockwise quarter turns as cubie permutations + orientation deltas.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

function identityCube() {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}
function multiply(c, m) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let to = 0; to < 8; to++) { const from = m.cp[to]; cp[to] = c.cp[from]; co[to] = (c.co[from] + m.co[to]) % 3; }
  for (let to = 0; to < 12; to++) { const from = m.ep[to]; ep[to] = c.ep[from]; eo[to] = (c.eo[from] + m.eo[to]) % 2; }
  return { cp, co, ep, eo };
}
// 18 moves: index = face*3 + power (0 quarter, 1 half, 2 counter-quarter).
const MOVE = [];
for (let face = 0; face < 6; face++) {
  let cur = identityCube();
  for (let p = 0; p < 3; p++) { cur = multiply(cur, BASIC[face]); MOVE.push(cur); }
}
function applyMoves(c, moves) {
  let cur = c;
  for (const m of moves) cur = multiply(cur, MOVE[m]);
  return cur;
}
function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}
function parseFacelets(s) {
  s = s.trim();
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  const c = identityCube();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[CORNER_FACELET[i][ori]], b = s[CORNER_FACELET[i][(ori + 1) % 3]], d = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === a && cc[1] === b && cc[2] === d);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j); c.cp[i] = j; c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b), o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j); c.ep[i] = j; c.eo[i] = o;
  }
  return c;
}

// ---------------------------------------------------------------- coordinates
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM = [];
for (let n = 0; n <= 12; n++) { BINOM.push(new Array(13).fill(0)); BINOM[n][0] = 1; for (let k = 1; k <= n; k++) BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k]; }

const POPCOUNT = new Uint8Array(256);
for (let i = 1; i < 256; i++) POPCOUNT[i] = POPCOUNT[i >> 1] + (i & 1);
function permRank(p) {
  // Lehmer code via seen-bitmask popcounts (p values are a permutation of 0..n-1).
  const n = p.length;
  let r = 0, seen = 0;
  for (let i = 0; i < n; i++) {
    const v = p[i];
    const smaller = v - POPCOUNT[seen & ((1 << v) - 1)];
    r += smaller * FACT[n - 1 - i];
    seen |= 1 << v;
  }
  return r;
}
function permDecode(r, n) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const p = new Array(n);
  for (let i = 0; i < n; i++) { const k = Math.floor(r / FACT[n - 1 - i]); r -= k * FACT[n - 1 - i]; p[i] = avail[k]; avail.splice(k, 1); }
  return p;
}
const POW3 = [1, 3, 9, 27, 81, 243, 729];
function twistOf(c) { let t = 0; for (let i = 0; i < 7; i++) t += c.co[i] * POW3[i]; return t; }
function flipOf(c) { let t = 0; for (let i = 0; i < 11; i++) t += c.eo[i] << i; return t; }
function sliceOf(c) {
  const pos = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) pos.push(i);
  return BINOM[pos[0]][1] + BINOM[pos[1]][2] + BINOM[pos[2]][3] + BINOM[pos[3]][4];
}
const SLICE_GOAL = 494;
function cornerPermOf(c) { return permRank(c.cp); }
function udEdgePermOf(c) { return permRank(c.ep.slice(0, 8)); }
function slicePermOf(c) { return permRank([c.ep[8] - 8, c.ep[9] - 8, c.ep[10] - 8, c.ep[11] - 8]); }

// ---------------------------------------------------------------- move tables
const twistMove = new Uint16Array(2187 * 18);
const flipMove = new Uint16Array(2048 * 18);
const sliceMove = new Uint16Array(495 * 18);
const cornerMove = new Uint16Array(40320 * 18);
const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U,U2,U',D,D2,D',R2,F2,L2,B2
const udEdgeMove = new Uint16Array(40320 * 10);
const slicePermMove = new Uint8Array(24 * 10);

function buildMoveTables() {
  for (let t = 0; t < 2187; t++) {
    const co = new Array(8);
    let x = t, sum = 0;
    for (let i = 0; i < 7; i++) { co[i] = x % 3; sum += co[i]; x = Math.floor(x / 3); }
    co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const mv = MOVE[m];
      let nt = 0;
      for (let to = 0; to < 7; to++) nt += ((co[mv.cp[to]] + mv.co[to]) % 3) * POW3[to];
      twistMove[t * 18 + m] = nt;
    }
  }
  for (let t = 0; t < 2048; t++) {
    const eo = new Array(12);
    let sum = 0;
    for (let i = 0; i < 11; i++) { eo[i] = (t >> i) & 1; sum += eo[i]; }
    eo[11] = sum % 2;
    for (let m = 0; m < 18; m++) {
      const mv = MOVE[m];
      let nt = 0;
      for (let to = 0; to < 11; to++) nt += ((eo[mv.ep[to]] + mv.eo[to]) % 2) << to;
      flipMove[t * 18 + m] = nt;
    }
  }
  for (let s = 0; s < 495; s++) {
    // decode combination (colex)
    let r = s;
    const pos = new Array(4);
    for (let k = 4; k >= 1; k--) { let p = k - 1; while (BINOM[p + 1][k] <= r) p++; pos[k - 1] = p; r -= BINOM[p][k]; }
    const ep = new Array(12);
    let nextUd = 0;
    const inSlice = new Set(pos);
    for (let i = 0; i < 12; i++) ep[i] = inSlice.has(i) ? 8 + pos.indexOf(i) : nextUd++;
    for (let m = 0; m < 18; m++) {
      const mv = MOVE[m];
      const np = [];
      for (let to = 0; to < 12; to++) if (ep[mv.ep[to]] >= 8) np.push(to);
      sliceMove[s * 18 + m] = BINOM[np[0]][1] + BINOM[np[1]][2] + BINOM[np[2]][3] + BINOM[np[3]][4];
    }
  }
  for (let cIdx = 0; cIdx < 40320; cIdx++) {
    const cp = permDecode(cIdx, 8);
    for (let m = 0; m < 18; m++) {
      const mv = MOVE[m];
      const ncp = new Array(8);
      for (let to = 0; to < 8; to++) ncp[to] = cp[mv.cp[to]];
      cornerMove[cIdx * 18 + m] = permRank(ncp);
    }
  }
  for (let eIdx = 0; eIdx < 40320; eIdx++) {
    const p = permDecode(eIdx, 8);
    const ep = [...p, 8, 9, 10, 11];
    for (let mi = 0; mi < 10; mi++) {
      const mv = MOVE[PHASE2_MOVES[mi]];
      const nep = new Array(12);
      for (let to = 0; to < 12; to++) nep[to] = ep[mv.ep[to]];
      udEdgeMove[eIdx * 10 + mi] = permRank(nep.slice(0, 8));
    }
  }
  for (let sIdx = 0; sIdx < 24; sIdx++) {
    const p = permDecode(sIdx, 4);
    const ep = [0, 1, 2, 3, 4, 5, 6, 7, p[0] + 8, p[1] + 8, p[2] + 8, p[3] + 8];
    for (let mi = 0; mi < 10; mi++) {
      const mv = MOVE[PHASE2_MOVES[mi]];
      const nep = new Array(12);
      for (let to = 0; to < 12; to++) nep[to] = ep[mv.ep[to]];
      slicePermMove[sIdx * 10 + mi] = permRank([nep[8] - 8, nep[9] - 8, nep[10] - 8, nep[11] - 8]);
    }
  }
}

// ---------------------------------------------------------------- pruning tables (BFS)
let pruneTwistSlice;
let pruneFlipSlice;
let pruneTwistFlip;
let pruneCornerSlice;
let pruneUdEdgeSlice;
let pruneCornerEdge3;
let pruneUdEdgeCorner3;
const edge3Move = new Uint16Array(336 * 10);
const corner3Move = new Uint16Array(336 * 10);
// cornerMin[cp]: phase-2 distance lower bound from the corner permutation
// alone (minimised over slice permutations); used as a cheap leaf filter.
let cornerMin;
// Partial coordinates: positions and order of cubies 0,1,2 among 8 positions
// (C(8,3) * 3! = 336 states). Paired with a full permutation coordinate
// they give strong phase-2 bounds at a fraction of a full pair table's cost.
function partialRank3(arr) {
  const pos = [], order = [];
  for (let i = 0; i < 8; i++) if (arr[i] < 3) { pos.push(i); order.push(arr[i]); }
  return (BINOM[pos[0]][1] + BINOM[pos[1]][2] + BINOM[pos[2]][3]) * 6 + permRank(order);
}
function partialDecode3(r) {
  const posRank = Math.floor(r / 6);
  const perm = permDecode(r % 6, 3);
  const pos = new Array(3);
  let x = posRank;
  for (let k = 3; k >= 1; k--) { let p = k - 1; while (BINOM[p + 1][k] <= x) p++; pos[k - 1] = p; x -= BINOM[p][k]; }
  const arr = new Array(8);
  let fill = 3;
  for (let i = 0; i < 8; i++) {
    const pi = pos.indexOf(i);
    arr[i] = pi >= 0 ? perm[pi] : fill++;
  }
  return arr;
}
function edge3Of(c) { return partialRank3(c.ep); }
function corner3Of(c) { return partialRank3(c.cp); }
function buildPartialMoves() {
  for (let r = 0; r < 336; r++) {
    const ep8 = partialDecode3(r);
    const ep = [...ep8, 8, 9, 10, 11];
    const cp = partialDecode3(r);
    for (let mi = 0; mi < 10; mi++) {
      const mv = MOVE[PHASE2_MOVES[mi]];
      const nep = new Array(12);
      for (let to = 0; to < 12; to++) nep[to] = ep[mv.ep[to]];
      edge3Move[r * 10 + mi] = partialRank3(nep);
      const ncp = new Array(8);
      for (let to = 0; to < 8; to++) ncp[to] = cp[mv.cp[to]];
      corner3Move[r * 10 + mi] = partialRank3(ncp);
    }
  }
}

function bfsPair(table, sizeA, sizeB, moveA, strideA, moveB, strideB, moveCount, startA, startB) {
  // Parallel (a, b) queues so the inner loop never divides an index apart.
  const scaledA = new Uint32Array(moveA.length);
  for (let i = 0; i < moveA.length; i++) scaledA[i] = moveA[i] * sizeB;
  const qa = new Uint32Array(table.length);
  const qb = new Uint32Array(table.length);
  table[startA * sizeB + startB] = 0;
  qa[0] = startA; qb[0] = startB;
  let head = 0, tail = 1, levelEnd = 1, d = 0;
  while (head < tail) {
    const nd = d + 1;
    while (head < levelEnd) {
      const a = qa[head], b = qb[head];
      head++;
      const aBase = a * strideA, bBase = b * strideB;
      for (let mi = 0; mi < moveCount; mi++) {
        const nIdx = scaledA[aBase + mi] + moveB[bBase + mi];
        if (table[nIdx] === 255) {
          table[nIdx] = nd;
          qa[tail] = moveA[aBase + mi];
          qb[tail] = moveB[bBase + mi];
          tail++;
        }
      }
    }
    levelEnd = tail;
    d = nd;
  }
}
const cornerMove2 = new Uint16Array(40320 * 10); // cornerMove restricted to phase-2 moves
function buildPruningTables() {
  bfsPair(pruneTwistSlice, 2187, 495, twistMove, 18, sliceMove, 18, 18, 0, SLICE_GOAL);
  bfsPair(pruneFlipSlice, 2048, 495, flipMove, 18, sliceMove, 18, 18, 0, SLICE_GOAL);
  bfsPair(pruneTwistFlip, 2187, 2048, twistMove, 18, flipMove, 18, 18, 0, 0);
  bfsPair(pruneCornerSlice, 40320, 24, cornerMove2, 10, slicePermMove, 10, 10, 0, 0);
  bfsPair(pruneCornerEdge3, 40320, 336, cornerMove2, 10, edge3Move, 10, 10, 0, 0);
  bfsPair(pruneUdEdgeSlice, 40320, 24, udEdgeMove, 10, slicePermMove, 10, 10, 0, 0);
  bfsPair(pruneUdEdgeCorner3, 40320, 336, udEdgeMove, 10, corner3Move, 10, 10, 0, 0);
  // cornerMin[cp]: strongest per-corner-perm phase-2 bound available without
  // knowing the rest of the state: max of the mins over the paired coords.
  const pcs = pruneCornerSlice, pce = pruneCornerEdge3;
  for (let cp = 0; cp < 40320; cp++) {
    let mnS = 255, mnE = 255;
    const bS = cp * 24, bE = cp * 336;
    for (let sp = 0; sp < 24; sp++) { const v = pcs[bS + sp]; if (v < mnS) mnS = v; }
    for (let e3 = 0; e3 < 336; e3++) { const v = pce[bE + e3]; if (v < mnE) mnE = v; }
    cornerMin[cp] = mnS > mnE ? mnS : mnE;
  }
}

// ---- phase-2-aware phase-1 pruning tables ----
// cornerReach[cp*17+r]: min cornerMin over corner perms reachable from cp
// in at most r moves (any of the 18). Lower-bounds the phase-2 distance of
// any G1 leaf reachable within r more phase-1 moves.
let cornerReach;
function buildCornerReach() {
  for (let cp = 0; cp < 40320; cp++) cornerReach[cp * 17] = cornerMin[cp];
  for (let r = 1; r <= 16; r++) {
    for (let cp = 0; cp < 40320; cp++) {
      let mn = cornerReach[cp * 17 + r - 1];
      if (mn > 0) {
        const base = cp * 18;
        for (let m = 0; m < 18; m++) {
          const v = cornerReach[cornerMove[base + m] * 17 + r - 1];
          if (v < mn) { mn = v; if (mn === 0) break; }
        }
      }
      cornerReach[cp * 17 + r] = mn;
    }
  }
}
// Edge-5 coordinate: positions and order of edges 0..4 among the 12 edge
// positions (C(12,5) * 5! = 95040 states). Unlike the UD-edge permutation
// it is closed under all 18 moves, so it supports a reach table like
// cornerReach: e5Reach[e5*17+r] lower-bounds the phase-2 distance of any
// G1 leaf reachable within r more phase-1 moves, from the edge side.
const E5_STATES = 95040;
let e5Move;
let e5Reach;
function e5OfEp(ep) {
  let comb = 0, k = 0;
  const order = [];
  for (let i = 0; i < 12; i++) {
    if (ep[i] < 5) { comb += BINOM[i][k + 1]; order.push(ep[i]); k++; }
  }
  return comb * 120 + permRank(order);
}
function e5Of(c) { return e5OfEp(c.ep); }
function buildEdge5() {
  // Move table: decode a representative edge arrangement per state.
  for (let s = 0; s < E5_STATES; s++) {
    const combRank = Math.floor(s / 120);
    const perm = permDecode(s % 120, 5);
    const pos = new Array(5);
    let x = combRank;
    for (let k = 5; k >= 1; k--) { let p = k - 1; while (BINOM[p + 1][k] <= x) p++; pos[k - 1] = p; x -= BINOM[p][k]; }
    const ep = new Array(12);
    let fill = 5;
    for (let i = 0; i < 12; i++) {
      const pi = pos.indexOf(i);
      ep[i] = pi >= 0 ? perm[pi] : fill++;
    }
    for (let m = 0; m < 18; m++) {
      const mv = MOVE[m];
      const nep = new Array(12);
      for (let to = 0; to < 12; to++) nep[to] = ep[mv.ep[to]];
      e5Move[s * 18 + m] = e5OfEp(nep);
    }
  }
  // e5Min: for each (udEdgePerm, slicePerm) the phase-2 bound is
  // max(pruneUdEdgeSlice, min over corner3 of pruneUdEdgeCorner3); e5Min
  // minimises that over all full edge states projecting to the e5 state.
  const edgeMin3 = new Uint8Array(40320);
  for (let ep = 0; ep < 40320; ep++) {
    let mn = 255;
    for (let c3 = 0; c3 < 336; c3++) { const v = pruneUdEdgeCorner3[ep * 336 + c3]; if (v < mn) mn = v; }
    edgeMin3[ep] = mn;
  }
  const e5Min = new Uint8Array(E5_STATES).fill(255);
  const epFull = new Array(12);
  for (let ep = 0; ep < 40320; ep++) {
    const p8 = permDecode(ep, 8);
    for (let i = 0; i < 8; i++) epFull[i] = p8[i];
    const base = edgeMin3[ep];
    for (let sp = 0; sp < 24; sp++) {
      const p4 = permDecode(sp, 4);
      for (let i = 0; i < 4; i++) epFull[8 + i] = p4[i] + 8;
      const b = pruneUdEdgeSlice[ep * 24 + sp];
      const bound = b > base ? b : base;
      const e5 = e5OfEp(epFull);
      if (bound < e5Min[e5]) e5Min[e5] = bound;
    }
  }
  for (let s = 0; s < E5_STATES; s++) e5Reach[s * 17] = e5Min[s];
  for (let r = 1; r <= 16; r++) {
    for (let s = 0; s < E5_STATES; s++) {
      let mn = e5Reach[s * 17 + r - 1];
      if (mn > 0) {
        const base = s * 18;
        for (let m = 0; m < 18; m++) {
          const v = e5Reach[e5Move[base + m] * 17 + r - 1];
          if (v < mn) { mn = v; if (mn === 0) break; }
        }
      }
      e5Reach[s * 17 + r] = mn;
    }
  }
}

// Joint corner-3 / edge-3-wide reach bound. c3 tracks corners 0,1,2 among
// the 8 corner positions (336 states); e3w tracks edges 0,1,2 among all 12
// edge positions (1320 states). Both are closed under all 18 moves. The
// BFS distance in the projected phase-2 graph lower-bounds the phase-2
// distance of any full state projecting to the pair, and
// jointReach[j*17+r] minimises it over pairs reachable within r moves.
// Unlike cornerReach/e5Reach (independent minima), the joint table keeps
// the corner/edge correlation, so it can exceed both.
const E3W_STATES = 1320;
let c3Move18;
let e3wMove;
let jointReach;
function e3wOfEp(ep) {
  let comb = 0, k = 0;
  const order = [];
  for (let i = 0; i < 12; i++) if (ep[i] < 3) { comb += BINOM[i][k + 1]; order.push(ep[i]); k++; }
  return comb * 6 + permRank(order);
}
function buildJointReach() {
  for (let r = 0; r < 336; r++) {
    const cp = partialDecode3(r);
    for (let m = 0; m < 18; m++) {
      const mv = MOVE[m];
      const ncp = new Array(8);
      for (let to = 0; to < 8; to++) ncp[to] = cp[mv.cp[to]];
      c3Move18[r * 18 + m] = partialRank3(ncp);
    }
  }
  for (let s = 0; s < E3W_STATES; s++) {
    const combRank = Math.floor(s / 6);
    const perm = permDecode(s % 6, 3);
    const pos = new Array(3);
    let x = combRank;
    for (let k = 3; k >= 1; k--) { let p = k - 1; while (BINOM[p + 1][k] <= x) p++; pos[k - 1] = p; x -= BINOM[p][k]; }
    const ep = new Array(12);
    let fill = 3;
    for (let i = 0; i < 12; i++) {
      const pi = pos.indexOf(i);
      ep[i] = pi >= 0 ? perm[pi] : fill++;
    }
    for (let m = 0; m < 18; m++) {
      const mv = MOVE[m];
      const nep = new Array(12);
      for (let to = 0; to < 12; to++) nep[to] = ep[mv.ep[to]];
      e3wMove[s * 18 + m] = e3wOfEp(nep);
    }
  }
  const dist = new Uint8Array(336 * E3W_STATES).fill(255);
  const qa = new Uint32Array(dist.length), qb = new Uint32Array(dist.length);
  dist[0] = 0;
  qa[0] = 0; qb[0] = 0;
  let head = 0, tail = 1, levelEnd = 1, d = 0;
  const c3m2 = new Uint16Array(336 * 10), e3wm2 = new Uint16Array(E3W_STATES * 10);
  for (let r = 0; r < 336; r++) for (let mi = 0; mi < 10; mi++) c3m2[r * 10 + mi] = c3Move18[r * 18 + PHASE2_MOVES[mi]];
  for (let s = 0; s < E3W_STATES; s++) for (let mi = 0; mi < 10; mi++) e3wm2[s * 10 + mi] = e3wMove[s * 18 + PHASE2_MOVES[mi]];
  while (head < tail) {
    const nd = d + 1;
    while (head < levelEnd) {
      const a = qa[head], b = qb[head];
      head++;
      const aB = a * 10, bB = b * 10;
      for (let mi = 0; mi < 10; mi++) {
        const na = c3m2[aB + mi], nb = e3wm2[bB + mi];
        const nIdx = na * E3W_STATES + nb;
        if (dist[nIdx] === 255) { dist[nIdx] = nd; qa[tail] = na; qb[tail] = nb; tail++; }
      }
    }
    levelEnd = tail;
    d = nd;
  }
  const J = 336 * E3W_STATES;
  for (let j = 0; j < J; j++) jointReach[j * 17] = dist[j];
  for (let r = 1; r <= 16; r++) {
    for (let a = 0; a < 336; a++) {
      const aB = a * 18;
      for (let b = 0; b < E3W_STATES; b++) {
        const j = a * E3W_STATES + b;
        let mn = jointReach[j * 17 + r - 1];
        if (mn > 0) {
          const bB = b * 18;
          for (let m = 0; m < 18; m++) {
            const v = jointReach[(c3Move18[aB + m] * E3W_STATES + e3wMove[bB + m]) * 17 + r - 1];
            if (v < mn) { mn = v; if (mn === 0) break; }
          }
        }
        jointReach[j * 17 + r] = mn;
      }
    }
  }
}

// Exact phase-1 distances: BFS from the G1 goal in (twist, flip, slice)
// space to depth 8 (~103M states, 8.6M symmetry orbits). The pair pruning
// tables underestimate the true distance by 1-4 at mid-depths; exact
// distances prune every child with rem in {6,7,8} precisely, which cuts
// deep phase-1 trees several-fold. Distances are invariant under the 16
// symmetries of the UD axis, so states are stored by symmetry orbit in an
// open-addressing hash: canonicalise the coordinate triple under all 16
// symmetries (conjugate tables), then probe.
const EH_DEPTH = 8;
const EH_APPLY = 8;
const EH_CAP = 1 << 24;
const EH_MASK = EH_CAP - 1;
let ehKeys;
let ehDist;
const twistConj = new Uint16Array(2187 * 16);
const flipConj = new Uint16Array(2048 * 16);
const flipCorr = new Uint16Array(495 * 16);
const sliceConj = new Uint16Array(495 * 16);
function toFacelets(c) {
  const out = new Array(54);
  for (let f = 0; f < 6; f++) out[f * 9 + 4] = FACES[f];
  for (let i = 0; i < 8; i++) {
    const col = CORNER_COLOR[c.cp[i]];
    for (let k = 0; k < 3; k++) out[CORNER_FACELET[i][(c.co[i] + k) % 3]] = col[k];
  }
  for (let i = 0; i < 12; i++) {
    const col = EDGE_COLOR[c.ep[i]];
    out[EDGE_FACELET[i][c.eo[i]]] = col[0];
    out[EDGE_FACELET[i][1 - c.eo[i]]] = col[1];
  }
  return out.join('');
}
function buildSymmetries() {
  const syms = [];
  for (const sy of [1, -1]) for (const [xx, xz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) for (const sz of [1, -1]) {
    const xImg = [xx, 0, xz], yImg = [0, sy, 0];
    const cross = [xImg[1] * yImg[2] - xImg[2] * yImg[1], xImg[2] * yImg[0] - xImg[0] * yImg[2], xImg[0] * yImg[1] - xImg[1] * yImg[0]];
    const zImg = cross.map((v) => v * sz);
    const rot = ([x, y, z]) => [xImg[0] * x + yImg[0] * y + zImg[0] * z, xImg[1] * x + yImg[1] * y + zImg[1] * z, xImg[2] * x + yImg[2] * y + zImg[2] * z];
    const rotInv = ([x, y, z]) => [xImg[0] * x + xImg[1] * y + xImg[2] * z, yImg[0] * x + yImg[1] * y + yImg[2] * z, zImg[0] * x + zImg[1] * y + zImg[2] * z];
    syms.push(buildRotation(rot, rotInv));
  }
  return syms;
}
function buildConjTables() {
  const syms = buildSymmetries();
  const conjCube = (c, sym) => parseFacelets(rotateString(toFacelets(c), sym));
  for (let t = 0; t < 2187; t++) {
    const c = identityCube();
    let x = t, sum = 0;
    for (let i = 0; i < 7; i++) { c.co[i] = x % 3; sum += c.co[i]; x = Math.floor(x / 3); }
    c.co[7] = (3 - (sum % 3)) % 3;
    for (let s = 0; s < 16; s++) twistConj[t * 16 + s] = twistOf(conjCube(c, syms[s]));
  }
  for (let t = 0; t < 2048; t++) {
    const c = identityCube();
    let sum = 0;
    for (let i = 0; i < 11; i++) { c.eo[i] = (t >> i) & 1; sum += c.eo[i]; }
    c.eo[11] = sum % 2;
    for (let s = 0; s < 16; s++) flipConj[t * 16 + s] = flipOf(conjCube(c, syms[s]));
  }
  for (let t = 0; t < 2187; t++) {
    let mv = Infinity, mask = 0;
    for (let s = 0; s < 16; s++) {
      const v = twistConj[t * 16 + s];
      if (v < mv) { mv = v; mask = 1 << s; } else if (v === mv) mask |= 1 << s;
    }
    twistMinVal[t] = mv; twistMinMask[t] = mask;
  }
  for (let t = 0; t < 495; t++) {
    const c = identityCube();
    let r = t; const pos = new Array(4);
    for (let k = 4; k >= 1; k--) { let p = k - 1; while (BINOM[p + 1][k] <= r) p++; pos[k - 1] = p; r -= BINOM[p][k]; }
    const inSlice = new Set(pos);
    let nextUd = 0;
    for (let i = 0; i < 12; i++) c.ep[i] = inSlice.has(i) ? 8 + pos.indexOf(i) : nextUd++;
    for (let s = 0; s < 16; s++) {
      const cc = conjCube(c, syms[s]);
      sliceConj[t * 16 + s] = sliceOf(cc);
      // Edge orientation reference swaps FB/LR under some symmetries, so the
      // conjugated flip also depends on where the slice edges sit:
      // flip'(fl, sl, s) = flipConj[fl][s] XOR flipCorr[sl][s].
      flipCorr[t * 16 + s] = flipOf(cc) ^ flipConj[s];
    }
  }
}
const twistMinVal = new Uint16Array(2187);
const twistMinMask = new Uint16Array(2187);
function canonKey(tw, fl, sl) {
  const base = twistMinVal[tw] * 2048;
  const flB = fl * 16, slB = sl * 16;
  let mask = twistMinMask[tw];
  let mn = Infinity;
  while (mask) {
    const s = 31 - Math.clz32(mask & -mask);
    const k = (base + (flipConj[flB + s] ^ flipCorr[slB + s])) * 495 + sliceConj[slB + s];
    if (k < mn) mn = k;
    mask &= mask - 1;
  }
  return mn;
}
function exactDist(tw, fl, sl) {
  const k = canonKey(tw, fl, sl);
  let i = (Math.imul(k, 2654435761) >>> 0) & EH_MASK;
  while (true) {
    const kk = ehKeys[i];
    if (kk === k + 1) return ehDist[i];
    if (kk === 0) return 99;
    i = (i + 1) & EH_MASK;
  }
}
function buildExactH1() {
  const ehKeyOf = (tw, fl, sl) => (tw * 2048 + fl) * 495 + sl;
  // BFS over symmetry orbits: each orbit stored once (canonical key -> dist),
  // frontier holds one representative state per orbit.
  let reps = new Uint32Array(1 << 20);
  let repLen = 0;
  const ehInsert = (tw, fl, sl, d) => {
    const k = canonKey(tw, fl, sl);
    let i = (Math.imul(k, 2654435761) >>> 0) & EH_MASK;
    while (ehKeys[i] !== 0) {
      if (ehKeys[i] === k + 1) return false;
      i = (i + 1) & EH_MASK;
    }
    ehKeys[i] = k + 1; ehDist[i] = d;
    return true;
  };
  ehInsert(0, 0, SLICE_GOAL, 0);
  reps[repLen++] = ehKeyOf(0, 0, SLICE_GOAL);
  let fStart = 0;
  for (let d = 1; d <= EH_DEPTH; d++) {
    const fEnd = repLen;
    for (let fi = fStart; fi < fEnd; fi++) {
      const k = reps[fi];
      const sl = k % 495, tmp = (k - sl) / 495, fl = tmp % 2048, tw = (tmp - fl) / 2048;
      const twB = tw * 18, flB = fl * 18, slB = sl * 18;
      for (let m = 0; m < 18; m++) {
        const ntw = twistMove[twB + m], nfl = flipMove[flB + m], nsl = sliceMove[slB + m];
        if (ehInsert(ntw, nfl, nsl, d)) {
          if (repLen === reps.length) { const g = new Uint32Array(reps.length * 2); g.set(reps); reps = g; }
          reps[repLen++] = ehKeyOf(ntw, nfl, nsl);
        }
      }
    }
    fStart = fEnd;
  }
}

// ---------------------------------------------------------------- search
function faceOf(m) { return Math.floor(m / 3); }
function moveAllowed(m, prevFace) {
  const f = faceOf(m);
  if (prevFace < 0) return true;
  if (f === prevFace) return false;
  if (f % 3 === prevFace % 3 && f < prevFace) return false; // canonical opposite-face order
  return true;
}
// Allowed moves per previous face (index prevFace + 1), precomputed.
const ALLOWED = [];
const ALLOWED_LEN = [];
const FACE_OF = new Int8Array(18);
for (let m = 0; m < 18; m++) FACE_OF[m] = Math.floor(m / 3);
for (let pf = -1; pf < 6; pf++) {
  const list = [];
  for (let m = 0; m < 18; m++) if (moveAllowed(m, pf)) list.push(m);
  ALLOWED.push(Int8Array.from(list));
  ALLOWED_LEN.push(list.length);
}
function h1(tw, fl, sl) {
  const a = pruneTwistSlice[tw * 495 + sl];
  const b = pruneFlipSlice[fl * 495 + sl];
  const c = pruneTwistFlip[tw * 2048 + fl];
  const m = a > b ? a : b;
  return m > c ? m : c;
}
function h2(cp, ep, sp, e3, c3) {
  const a = pruneCornerSlice[cp * 24 + sp];
  const b = pruneUdEdgeSlice[ep * 24 + sp];
  const c = pruneCornerEdge3[cp * 336 + e3];
  const d = pruneUdEdgeCorner3[ep * 336 + c3];
  let m = a > b ? a : b;
  if (c > m) m = c;
  return d > m ? d : m;
}

let nodes = 0; // phase-1 nodes (budgets and pools count these)
let nodeBudget = Infinity;
let p2nodes = 0; // phase-2 nodes (capped per call, not pooled)

function phase1First(tw, fl, sl, limit) {
  const path = [];
  function dfs(tw, fl, sl, depth, prevFace) {
    if (++nodes > nodeBudget) return false;
    if (depth === limit) return tw === 0 && fl === 0 && sl === SLICE_GOAL;
    if (h1(tw, fl, sl) > limit - depth) return false;
    for (let m = 0; m < 18; m++) {
      if (!moveAllowed(m, prevFace)) continue;
      path.push(m);
      if (dfs(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m], depth + 1, faceOf(m))) return true;
      path.pop();
      if (nodes > nodeBudget) return false;
    }
    return false;
  }
  return dfs(tw, fl, sl, 0, -1) ? path.slice() : null;
}

// ------------------------------------------------- phase-2 pattern database
// BFS from the solved state over phase-2 coordinates to depth 8, stored in
// an open-addressing hash table keyed by (cornerPerm, udEdgePerm, slicePerm).
// A state in the table has an exact phase-2 distance and a stored solving
// path; a state outside it is at distance >= 9. Together with the pair
// pruning tables this makes bounded phase-2 search nearly exact.
const P2_CAP = 1 << 23;
const P2_MASK = P2_CAP - 1;
const P2_DEPTH = 8;
let p2Keys;
let p2Parent; // parent slot index (root: itself)
let p2Move;
let p2Dist;
let p2Count = 0;

function p2Hash(key) {
  let h = Math.imul(key % 4294967296, 2654435761);
  h ^= Math.imul(Math.floor(key / 4294967296) + 1, 40503);
  return (h >>> 0) & P2_MASK;
}
let p2Keys32V = null, p2TagV = null;
function p2Find(key) {
  let i = p2Hash(key);
  if (p2TagV) {
    const lo = key % 4294967296, hi = Math.floor(key / 4294967296);
    while (true) {
      const t = p2TagV[i];
      if (t === 0xFF) return -1;
      if (p2Keys32V[i] === lo && (t >> 4) === hi) return i;
      i = (i + 1) & P2_MASK;
    }
  }
  while (true) {
    const k = p2Keys[i];
    if (k === key) return i;
    if (k === -1) return -1;
    i = (i + 1) & P2_MASK;
  }
}
function p2Insert(key, parentIdx, move, dist) {
  let i = p2Hash(key);
  while (p2Keys[i] !== -1) {
    if (p2Keys[i] === key) return -1;
    i = (i + 1) & P2_MASK;
  }
  p2Keys[i] = key; p2Parent[i] = parentIdx; p2Move[i] = move; p2Dist[i] = dist;
  p2Count++;
  return i;
}
function buildPhase2Table() {
  const root = p2Insert(0, 0, 0, 0);
  p2Parent[root] = root;
  let frontier = [root];
  for (let d = 0; d < P2_DEPTH; d++) {
    const next = [];
    for (const idx of frontier) {
      const key = p2Keys[idx];
      const sp = key % 24;
      const tmp = Math.floor(key / 24);
      const ep = tmp % 40320;
      const cp = Math.floor(tmp / 40320);
      for (let mi = 0; mi < 10; mi++) {
        const nkey = (cornerMove2[cp * 10 + mi] * 40320 + udEdgeMove[ep * 10 + mi]) * 24 + slicePermMove[sp * 10 + mi];
        const ni = p2Insert(nkey, idx, mi, d + 1);
        if (ni >= 0) next.push(ni);
      }
    }
    frontier = next;
  }
}
function invMove(m) { return faceOf(m) * 3 + [2, 1, 0][m % 3]; }
function p2Path(key) {
  const moves = [];
  let i = p2Find(key);
  while (p2Parent[i] !== i) {
    moves.push(invMove(PHASE2_MOVES[p2Move[i]]));
    i = p2Parent[i];
  }
  return moves;
}
// Exact distance when the state is in the table, else max(pruning bound, 9).
function p2Bound(cp, ep, sp, e3, c3) {
  const i = p2Find((cp * 40320 + ep) * 24 + sp);
  if (i >= 0) return p2Dist[i];
  const h = h2(cp, ep, sp, e3, c3);
  return h > P2_DEPTH + 1 ? h : P2_DEPTH + 1;
}

// Shortest phase-2 solution of length <= limit, or null. When firstFace >= 0
// the first move must have that face (used to exploit junction merging).
// Each total-length iteration has its own node cap: if proving that total
// impossible costs too much, move on to the next total instead of burning
// the whole budget on optimality.
const PER_T_CAP = 1200000;
let nodeCap = Infinity;
function phase2Solve(cp, ep, sp, e3, c3, limit, firstFace = -1) {
  const lb = p2Bound(cp, ep, sp, e3, c3);
  for (let T = lb; T <= limit; T++) {
    nodeCap = p2nodes + PER_T_CAP;
    const res = phase2Dfs(cp, ep, sp, e3, c3, T, firstFace);
    if (res) return res;
  }
  return null;
}
// Branch-and-bound phase 2: one DFS that keeps the best complete solution
// found so far and prunes against it, instead of restarting per total
// length. Returns the shortest solution found within the node cap (length
// at most limit), or null.
function phase2SolveBB(cp, ep, sp, e3, c3, limit, firstFace = -1) {
  nodeCap = p2nodes + PER_T_CAP * 2;
  const capAtEntry = nodeCap;
  let best = null;
  let bestLen = limit + 1;
  const path = [];
  function dfs(cp, ep, sp, e3, c3, depth, prevFace) {
    if (++p2nodes > nodeCap) return;
    const key = (cp * 40320 + ep) * 24 + sp;
    const ti = p2Find(key);
    if (ti >= 0 && !(depth === 0 && firstFace >= 0)) {
      const cand = depth + p2Dist[ti];
      if (cand < bestLen) { best = path.concat(p2Path(key)); bestLen = cand; }
      return;
    }
    const bound = ti >= 0 ? p2Dist[ti] : Math.max(h2(cp, ep, sp, e3, c3), P2_DEPTH + 1);
    if (depth + bound >= bestLen) return;
    const miB = p2MiBuf[depth], bB = p2BBuf[depth], cpB = p2CpBuf[depth], epB = p2EpBuf[depth], spB = p2SpBuf[depth], e3B = p2E3Buf[depth], c3B = p2C3Buf[depth], srt = p2SrtBuf[depth];
    const cpBase = cp * 10, epBase = ep * 10, spBase = sp * 10, e3Base = e3 * 10, c3Base = c3 * 10;
    let cnt = 0;
    for (let mi = 0; mi < 10; mi++) {
      const m = PHASE2_MOVES[mi];
      if (depth === 0 && firstFace >= 0 && FACE_OF[m] !== firstFace) continue;
      if (!moveAllowed(m, prevFace)) continue;
      const ncp = cornerMove2[cpBase + mi], nep = udEdgeMove[epBase + mi], nsp = slicePermMove[spBase + mi], ne3 = edge3Move[e3Base + mi], nc3 = corner3Move[c3Base + mi];
      const nb = p2Bound(ncp, nep, nsp, ne3, nc3);
      if (depth + 1 + nb >= bestLen) continue;
      miB[cnt] = mi; bB[cnt] = nb; cpB[cnt] = ncp; epB[cnt] = nep; spB[cnt] = nsp; e3B[cnt] = ne3; c3B[cnt] = nc3;
      cnt++;
    }
    p2CntB.fill(0);
    for (let i = 0; i < cnt; i++) p2CntB[bB[i]]++;
    let acc = 0;
    for (let v = 0; v < 24; v++) { p2PosB[v] = acc; acc += p2CntB[v]; }
    for (let i = 0; i < cnt; i++) srt[p2PosB[bB[i]]++] = i;
    for (let i = 0; i < cnt; i++) {
      const ci = srt[i];
      path.push(PHASE2_MOVES[miB[ci]]);
      dfs(cpB[ci], epB[ci], spB[ci], e3B[ci], c3B[ci], depth + 1, FACE_OF[PHASE2_MOVES[miB[ci]]]);
      path.pop();
      if (p2nodes > nodeCap) return;
    }
  }
  dfs(cp, ep, sp, e3, c3, 0, -1);
  return best;
}
const p2MiBuf = [], p2BBuf = [], p2CpBuf = [], p2EpBuf = [], p2SpBuf = [], p2E3Buf = [], p2C3Buf = [], p2SrtBuf = [];
for (let d = 0; d <= 24; d++) {
  p2MiBuf.push(new Int8Array(10)); p2BBuf.push(new Int8Array(10));
  p2CpBuf.push(new Uint16Array(10)); p2EpBuf.push(new Uint16Array(10));
  p2SpBuf.push(new Uint8Array(10)); p2E3Buf.push(new Uint16Array(10));
  p2C3Buf.push(new Uint16Array(10)); p2SrtBuf.push(new Int8Array(10));
}
const p2CntB = new Int8Array(24), p2PosB = new Int8Array(24);
function phase2Dfs(cp, ep, sp, e3, c3, T, firstFace) {
  const path = [];
  function dfs(cp, ep, sp, e3, c3, depth, prevFace) {
    if (++p2nodes > nodeCap) return null;
    const key = (cp * 40320 + ep) * 24 + sp;
    const ti = p2Find(key);
    if (ti >= 0 && !(depth === 0 && firstFace >= 0)) {
      return depth + p2Dist[ti] <= T ? path.concat(p2Path(key)) : null;
    }
    const bound = ti >= 0 ? p2Dist[ti] : Math.max(h2(cp, ep, sp, e3, c3), P2_DEPTH + 1);
    if (depth + bound > T) return null;
    const miB = p2MiBuf[depth], bB = p2BBuf[depth], cpB = p2CpBuf[depth], epB = p2EpBuf[depth], spB = p2SpBuf[depth], e3B = p2E3Buf[depth], c3B = p2C3Buf[depth], srt = p2SrtBuf[depth];
    const cpBase = cp * 10, epBase = ep * 10, spBase = sp * 10, e3Base = e3 * 10, c3Base = c3 * 10;
    let cnt = 0;
    for (let mi = 0; mi < 10; mi++) {
      const m = PHASE2_MOVES[mi];
      if (depth === 0 && firstFace >= 0 && faceOf(m) !== firstFace) continue;
      if (!moveAllowed(m, prevFace)) continue;
      const ncp = cornerMove2[cpBase + mi], nep = udEdgeMove[epBase + mi], nsp = slicePermMove[spBase + mi], ne3 = edge3Move[e3Base + mi], nc3 = corner3Move[c3Base + mi];
      const nb = p2Bound(ncp, nep, nsp, ne3, nc3);
      if (depth + 1 + nb > T) continue;
      miB[cnt] = mi; bB[cnt] = nb; cpB[cnt] = ncp; epB[cnt] = nep; spB[cnt] = nsp; e3B[cnt] = ne3; c3B[cnt] = nc3;
      cnt++;
    }
    p2CntB.fill(0);
    for (let i = 0; i < cnt; i++) p2CntB[bB[i]]++;
    let acc = 0;
    for (let v = 0; v < 24; v++) { p2PosB[v] = acc; acc += p2CntB[v]; }
    for (let i = 0; i < cnt; i++) srt[p2PosB[bB[i]]++] = i;
    for (let i = 0; i < cnt; i++) {
      const ci = srt[i];
      path.push(PHASE2_MOVES[miB[ci]]);
      const r = dfs(cpB[ci], epB[ci], spB[ci], e3B[ci], c3B[ci], depth + 1, faceOf(PHASE2_MOVES[miB[ci]]));
      if (r) return r;
      path.pop();
      if (p2nodes > nodeCap) return null;
    }
    return null;
  }
  return dfs(cp, ep, sp, e3, c3, 0, -1);
}

function solveBasic(cube) {
  if (isSolved(cube)) return [];
  const tw = twistOf(cube), fl = flipOf(cube), sl = sliceOf(cube);
  let p1 = null;
  for (let limit = h1(tw, fl, sl); limit <= 12 && !p1; limit++) p1 = phase1First(tw, fl, sl, limit);
  if (!p1) return null;
  const mid = applyMoves(cube, p1);
  const cp = cornerPermOf(mid), ep = udEdgePermOf(mid), sp = slicePermOf(mid), e3 = edge3Of(mid), c3 = corner3Of(mid);
  // Any phase-2 solution will do for the initial bound; the improvement
  // loop tightens it afterwards. A single bounded DFS finds one fast.
  nodeCap = p2nodes + 100000000;
  const p2 = phase2Dfs(cp, ep, sp, e3, c3, 24, -1);
  if (!p2) return null;
  return simplify(p1.concat(p2));
}

// Merge adjacent same-face turns (quarter units: power 0->1, 1->2, 2->3),
// then also merge same-face turns separated by one opposite-face turn
// (opposite faces commute, so the pair can be combined across it).
function simplify(moves) {
  const mergeAdjacent = (list) => {
    const out = [];
    for (const m of list) {
      out.push(m);
      while (out.length >= 2) {
        const a = out[out.length - 2], b = out[out.length - 1];
        if (faceOf(a) !== faceOf(b)) break;
        const units = ((a % 3) + 1 + (b % 3) + 1) % 4;
        out.pop(); out.pop();
        if (units !== 0) out.push(faceOf(a) * 3 + (units - 1));
      }
    }
    return out;
  };
  let cur = mergeAdjacent(moves);
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i + 2 < cur.length; i++) {
      const a = cur[i], b = cur[i + 1], c = cur[i + 2];
      if (faceOf(a) === faceOf(c) && faceOf(b) % 3 === faceOf(a) % 3 && faceOf(b) !== faceOf(a)) {
        const units = ((a % 3) + 1 + (c % 3) + 1) % 4;
        const repl = units === 0 ? [b] : [b, faceOf(a) * 3 + (units - 1)];
        cur = mergeAdjacent([...cur.slice(0, i), ...repl, ...cur.slice(i + 3)]);
        changed = true;
        break;
      }
    }
  }
  return cur;
}

function invertCube(c) {
  const inv = identityCube();
  for (let i = 0; i < 8; i++) { inv.cp[c.cp[i]] = i; inv.co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { inv.ep[c.ep[i]] = i; inv.eo[c.ep[i]] = c.eo[i]; }
  return inv;
}
function invertSolution(sol) {
  return sol.slice().reverse().map(invMove);
}

// Six search variants per cube: three choices of phase-1 axis (by whole-cube
// rotation conjugation), each also on the inverse cube. A variant's solution
// is mapped back (invert if needed, then rotate moves back) and verified by
// replay before it can become the cube's best.
function buildVariants(cube, faceletStr) {
  const variants = [];
  for (let axis = 0; axis < 3; axis++) {
    const rcube = axis === 0 ? cube : parseFacelets(rotateString(faceletStr, ROTATIONS[axis - 1]));
    if (!rcube) continue;
    for (let inv = 0; inv < 2; inv++) {
      const vcube = inv ? invertCube(rcube) : rcube;
      nodes = 0;
      nodeBudget = 1000000;
      const sol = solveBasic(vcube);
      if (sol) variants.push({ axis, inv, vcube, sol, minLeafBound: 999, done13: false, done14: false });
    }
  }
  variants.sort((a, b) => a.sol.length - b.sol.length);
  return variants;
}
function mapBackVariant(cube, entry) {
  let mapped = entry.inv ? invertSolution(entry.sol) : entry.sol;
  if (entry.axis !== 0) mapped = simplify(mapped.map((m) => ROTATIONS[entry.axis - 1].moveMap[m]));
  return isSolved(applyMoves(cube, mapped)) ? mapped : null;
}
function runVariant(cube, entry, bestLen, maxPhase1, levelCap, budget, minPhase1 = 0) {
  nodes = 0;
  nodeBudget = budget;
  entry.sol = improve(entry.vcube, entry.sol, bestLen, maxPhase1, levelCap, minPhase1);
  if (lastMinLeafBound < entry.minLeafBound) entry.minLeafBound = lastMinLeafBound;
  const spent = nodes;
  const mapped = mapBackVariant(cube, entry);
  return { mapped, spent };
}

// ------------------------------------------------------- axis conjugation
// Facelet geometry: each facelet has a cubie position and an outward normal.
// A whole-cube rotation permutes facelets by rotating both. Solving the
// rotated cube and mapping each move's face through the inverse rotation
// solves the original cube with a different phase-1 axis.
function faceletGeom(i) {
  const face = Math.floor(i / 9), idx = i % 9, r = Math.floor(idx / 3), c = idx % 3;
  switch (face) {
    case 0: return [c - 1, 1, r - 1, 0, 1, 0]; // U
    case 1: return [1, 1 - r, 1 - c, 1, 0, 0]; // R
    case 2: return [c - 1, 1 - r, 1, 0, 0, 1]; // F
    case 3: return [c - 1, -1, 1 - r, 0, -1, 0]; // D
    case 4: return [-1, 1 - r, c - 1, -1, 0, 0]; // L
    default: return [1 - c, 1 - r, -1, 0, 0, -1]; // B
  }
}
const FACE_NORMAL = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function buildRotation(rot, rotInv) {
  const indexOf = new Map();
  for (let i = 0; i < 54; i++) indexOf.set(faceletGeom(i).join(','), i);
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    const g = faceletGeom(i);
    const p = rot([g[0], g[1], g[2]]), n = rot([g[3], g[4], g[5]]);
    perm[i] = indexOf.get([...p, ...n].join(','));
  }
  // After rotating the physical cube, relabel colours by the same rotation
  // so the centres are standard again; the result is the conjugate cube in
  // the fixed-centre model, which is a legal state.
  const colorMap = new Array(6);
  for (let g = 0; g < 6; g++) {
    const n = rot(FACE_NORMAL[g]);
    colorMap[g] = FACE_NORMAL.findIndex((fn) => fn[0] === n[0] && fn[1] === n[1] && fn[2] === n[2]);
  }
  const moveMap = new Array(18);
  for (let m = 0; m < 18; m++) {
    const nOrig = rotInv(FACE_NORMAL[faceOf(m)]);
    const f = FACE_NORMAL.findIndex((n) => n[0] === nOrig[0] && n[1] === nOrig[1] && n[2] === nOrig[2]);
    moveMap[m] = f * 3 + (m % 3);
  }
  return { perm, moveMap, colorMap };
}
const ROTATIONS = [
  buildRotation(([x, y, z]) => [y, -x, z], ([x, y, z]) => [-y, x, z]), // UD axis -> RL axis
  buildRotation(([x, y, z]) => [x, z, -y], ([x, y, z]) => [x, -z, y]), // UD axis -> FB axis
];
function rotateString(s, rotation) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[rotation.perm[i]] = FACES[rotation.colorMap[FACES.indexOf(s[i])]];
  return out.join('');
}
const POOL_B = 15000000;
const POOL_C = 10000000;
const POOL_E = 5000000;
const POOL_D = 9000000;
const POOL_F = 3000000;
const POOL_G = 0;

// Improvement loop: stream phase-1 solutions by increasing length and pair
// each G1 leaf with a bounded phase-2 search that must beat the best total
// so far. Runs until the node budget is exhausted.
const MAX_PHASE1 = 12;
const LEVEL_NODE_CAP = 650000;

let lastMinLeafBound = 999;
function improve(cube, best, capLen = Infinity, maxPhase1 = MAX_PHASE1, levelCap = LEVEL_NODE_CAP, minPhase1 = 0) {
  let bestLen = Math.min(best.length, capLen);
  const tw = twistOf(cube), fl = flipOf(cube), sl = sliceOf(cube);
  const startL1 = h1(tw, fl, sl);
  const path = [];
  let stop = false;
  lastMinLeafBound = 999;

  // Leaf coordinates by replaying the path (cheaper than maintaining cubie
  // stacks at every node; leaves are a small fraction of nodes).
  const bufCpA = new Int8Array(8), bufCpB = new Int8Array(8);
  const bufEpA = new Int8Array(12), bufEpB = new Int8Array(12);
  function leafCoords() {
    bufCpA.set(cube.cp); bufEpA.set(cube.ep);
    let srcCp = bufCpA, dstCp = bufCpB, srcEp = bufEpA, dstEp = bufEpB;
    for (const m of path) {
      const mv = MOVE[m];
      for (let to = 0; to < 8; to++) dstCp[to] = srcCp[mv.cp[to]];
      for (let to = 0; to < 12; to++) dstEp[to] = srcEp[mv.ep[to]];
      [srcCp, dstCp] = [dstCp, srcCp];
      [srcEp, dstEp] = [dstEp, srcEp];
    }
    const cp = permRank(srcCp);
    const ep = permRank([srcEp[0], srcEp[1], srcEp[2], srcEp[3], srcEp[4], srcEp[5], srcEp[6], srcEp[7]]);
    const sp = permRank([srcEp[8] - 8, srcEp[9] - 8, srcEp[10] - 8, srcEp[11] - 8]);
    const e3 = partialRank3(srcEp);
    const c3 = partialRank3(srcCp);
    return [p2Bound(cp, ep, sp, e3, c3), path.slice(), cp, ep, sp, e3, c3];
  }

  function tryPhase2(p1, cp, ep, sp, e3, c3) {
    // Shortest phase 2 first. Then also try phase 2 constrained to start on
    // the same face phase 1 ended on: junction merging saves at least one
    // move there, so a phase 2 one move longer can still win overall.
    const p2 = phase2SolveBB(cp, ep, sp, e3, c3, bestLen - p1.length);
    if (p2) {
      const combined = simplify(p1.concat(p2));
      if (combined.length < bestLen) { best = combined; bestLen = combined.length; }
    }
    if (p1.length > 0 && !(p2 && p2.length > 0 && faceOf(p2[0]) === faceOf(p1[p1.length - 1]))) {
      const p2b = phase2SolveBB(cp, ep, sp, e3, c3, bestLen - p1.length + 1, faceOf(p1[p1.length - 1]));
      if (p2b) {
        const combined = simplify(p1.concat(p2b));
        if (combined.length < bestLen) { best = combined; bestLen = combined.length; }
      }
    }
  }

  const orderBuf = [], twBuf = [], flBuf = [], slBuf = [], hBuf = [], cpBuf = [], srtBuf = [], e5Buf = [], kbBuf = [];
  for (let d = 0; d <= 18; d++) {
    orderBuf.push(new Int8Array(18));
    twBuf.push(new Int16Array(18)); flBuf.push(new Int16Array(18));
    slBuf.push(new Int16Array(18)); hBuf.push(new Int8Array(18));
    cpBuf.push(new Uint16Array(18)); srtBuf.push(new Int8Array(18));
    e5Buf.push(new Int32Array(18)); kbBuf.push(new Int16Array(18));
  }
  const cntHv = new Int8Array(20), posHv = new Int8Array(20);
  let levelStartNodes = 0;

  // Streaming phase-1 DFS for one exact length: every G1 leaf that passes
  // a cheap corner-permutation filter is paired with phase 2 immediately,
  // so improvements tighten the bounds for the rest of the level. Interior
  // nodes are pruned by phase-2-aware bounds (cornerReach). Moves are
  // ordered by child phase-1 heuristic.
  function searchDfs(tw, fl, sl, cp, e5, depth, limit, prevFace, hv) {
    if (stop) return;
    if (++nodes > nodeBudget) { stop = true; return; }
    if (depth === limit) {
      const leafBound = cornerMin[cp] > e5Reach[e5 * 17] ? cornerMin[cp] : e5Reach[e5 * 17];
      if (hv === 0 && limit + leafBound - 1 < bestLen) {
        const [h, p1, lcp, lep, lsp, le3, lc3] = leafCoords();
        if (limit + h - 1 < lastMinLeafBound) lastMinLeafBound = limit + h - 1;
        if (limit + h - 1 < bestLen) tryPhase2(p1, lcp, lep, lsp, le3, lc3);
      }
      return;
    }
    if (hv > limit - depth) return;
    const rem0 = limit - depth;
    const rem0c = rem0 < 16 ? rem0 : 16;
    const reachBound = cornerReach[cp * 17 + rem0c] > e5Reach[e5 * 17 + rem0c] ? cornerReach[cp * 17 + rem0c] : e5Reach[e5 * 17 + rem0c];
    if (limit + reachBound - 1 >= bestLen) return;
    const ob = orderBuf[depth], tb = twBuf[depth], fb = flBuf[depth], sb = slBuf[depth], hb = hBuf[depth], cb = cpBuf[depth], srt = srtBuf[depth], eb = e5Buf[depth], kb = kbBuf[depth];
    const rem = limit - depth - 1;
    const remc = rem < 16 ? rem : 16;
    let cnt = 0;
    const twB = tw * 18, flB = fl * 18, slB = sl * 18, cpB = cp * 18, e5B = e5 * 18;
    const allow = ALLOWED[prevFace + 1];
    const allowLen = ALLOWED_LEN[prevFace + 1];
    for (let ai = 0; ai < allowLen; ai++) {
      const m = allow[ai];
      const ntw = twistMove[twB + m], nfl = flipMove[flB + m], nsl = sliceMove[slB + m];
      const ts = pruneTwistSlice[ntw * 495 + nsl];
      if (ts > rem) continue;
      const fs = pruneFlipSlice[nfl * 495 + nsl];
      if (fs > rem) continue;
      let ch = ts > fs ? ts : fs;
      if (!(rem >= 6 && rem <= EH_APPLY && ch >= rem - 1)) {
        const tf = pruneTwistFlip[ntw * 2048 + nfl];
        if (tf > rem) continue;
        if (tf > ch) ch = tf;
      }
          if (rem >= 6 && rem <= EH_APPLY && ch >= rem - 1) {
            const flB2 = nfl * 16, slB2 = nsl * 16, base2 = twistMinVal[ntw] * 2048;
            let mask2 = twistMinMask[ntw], ck = Infinity;
            while (mask2) { const s2 = 31 - Math.clz32(mask2 & -mask2); const kk = (base2 + (flipConj[flB2 + s2] ^ flipCorr[slB2 + s2])) * 495 + sliceConj[slB2 + s2]; if (kk < ck) ck = kk; mask2 &= mask2 - 1; }
            let ii = (Math.imul(ck, 2654435761) >>> 0) & EH_MASK, ed = 99;
            while (true) { const kkk = ehKeys[ii]; if (kkk === ck + 1) { ed = ehDist[ii]; break; } if (kkk === 0) break; ii = (ii + 1) & EH_MASK; }
            if (ed > rem) continue;
            ch = ed;
          }
                
      const ncp = cornerMove[cpB + m], ne5 = e5Move[e5B + m];
      let est = cornerReach[ncp * 17 + remc];
      if (limit + est - 1 >= bestLen) continue;
      { const e5r = e5Reach[ne5 * 17 + remc]; if (e5r > est) est = e5r; }
      if (limit + est - 1 >= bestLen) continue;
      ob[cnt] = m; tb[cnt] = ntw; fb[cnt] = nfl; sb[cnt] = nsl; hb[cnt] = ch; cb[cnt] = ncp; eb[cnt] = ne5;
      kb[cnt] = est * 32 + ch;
      cnt++;
    }
    for (let i = 0; i < cnt; i++) srt[i] = i;
    for (let i = 1; i < cnt; i++) {
      const key = srt[i], kv = kb[key];
      let j = i - 1;
      while (j >= 0 && kb[srt[j]] > kv) { srt[j + 1] = srt[j]; j--; }
      srt[j + 1] = key;
    }
    for (let i = 0; i < cnt; i++) {
      const ci = srt[i];
      path.push(ob[ci]);
      searchDfs(tb[ci], fb[ci], sb[ci], cb[ci], eb[ci], depth + 1, limit, FACE_OF[ob[ci]], hb[ci]);
      path.pop();
      if (stop || nodes - levelStartNodes > levelCap) return;
    }
  }

  const cp0 = cornerPermOf(cube);
  const e50 = e5Of(cube);
  for (let L1 = Math.max(startL1, minPhase1); L1 <= maxPhase1 && L1 < bestLen && !stop; L1++) {
    levelStartNodes = nodes;
    searchDfs(tw, fl, sl, cp0, e50, 0, L1, -1, startL1);
  }
  return best;
}

// Resumable exact-length phase-1 search: an explicit-stack DFS whose state
// persists between steps, so a truncated level can be continued later
// without re-exploring nodes. Used by the deep passes to screen variants
// cheaply and then spend the pool only where leaf bounds look promising.
function createLevelSearch(cube, best, L1) {
  const obA = [], tbA = [], fbA = [], sbA = [], hbA = [], cbA = [], srtA = [], ebA = [], kbA = [], c3A = [], e3wA = [];
  for (let d = 0; d <= L1; d++) {
    obA.push(new Int8Array(18)); tbA.push(new Int16Array(18)); fbA.push(new Int16Array(18));
    sbA.push(new Int16Array(18)); hbA.push(new Int8Array(18)); cbA.push(new Uint16Array(18)); srtA.push(new Int8Array(18));
    ebA.push(new Int32Array(18)); kbA.push(new Int16Array(18)); c3A.push(new Uint16Array(18)); e3wA.push(new Uint16Array(18));
  }
  const st = {
    cube, L1, depth: 0, path: [], done: false,
    best, bestLen: best.length, capLen: Infinity, minLeafBound: 999, goodLeaves: 0, spent: 0,
    fTw: new Int32Array(20), fFl: new Int32Array(20), fSl: new Int32Array(20),
    fCp: new Int32Array(20), fHv: new Int32Array(20), fPf: new Int32Array(20), fE5: new Int32Array(20), fC3: new Int32Array(20), fE3w: new Int32Array(20),
    fCnt: new Int32Array(20), fNext: new Int32Array(20),
    obA, tbA, fbA, sbA, hbA, cbA, srtA, ebA, kbA, c3A, e3wA,
  };
  st.fTw[0] = twistOf(cube); st.fFl[0] = flipOf(cube); st.fSl[0] = sliceOf(cube);
  st.fCp[0] = cornerPermOf(cube); st.fHv[0] = h1(st.fTw[0], st.fFl[0], st.fSl[0]); st.fPf[0] = -1; st.fE5[0] = e5Of(cube);
  st.fC3[0] = partialRank3(cube.cp); st.fE3w[0] = e3wOfEp(cube.ep);
  st.fCnt[0] = -1; st.fNext[0] = 0;
  return st;
}
const lsCntHv = new Int8Array(20), lsPosHv = new Int8Array(20);
function levelSearchStep(st, allowance, capLen) {
  if (st.done) return 0;
  st.capLen = capLen;
  nodes = 0;
  nodeBudget = allowance;
  const cube = st.cube, L1 = st.L1, path = st.path;
  const fTw = st.fTw, fFl = st.fFl, fSl = st.fSl, fCp = st.fCp, fHv = st.fHv, fPf = st.fPf, fCnt = st.fCnt, fNext = st.fNext, fE5 = st.fE5, fC3 = st.fC3, fE3w = st.fE3w;
  const obA = st.obA, tbA = st.tbA, fbA = st.fbA, sbA = st.sbA, hbA = st.hbA, cbA = st.cbA, srtA = st.srtA, ebA = st.ebA, kbA = st.kbA, c3A = st.c3A, e3wA = st.e3wA;
  const bufCpA = new Int8Array(8), bufCpB = new Int8Array(8);
  const bufEpA = new Int8Array(12), bufEpB = new Int8Array(12);
  function leafCoords() {
    bufCpA.set(cube.cp); bufEpA.set(cube.ep);
    let srcCp = bufCpA, dstCp = bufCpB, srcEp = bufEpA, dstEp = bufEpB;
    for (const m of path) {
      const mv = MOVE[m];
      for (let to = 0; to < 8; to++) dstCp[to] = srcCp[mv.cp[to]];
      for (let to = 0; to < 12; to++) dstEp[to] = srcEp[mv.ep[to]];
      [srcCp, dstCp] = [dstCp, srcCp];
      [srcEp, dstEp] = [dstEp, srcEp];
    }
    const cp = permRank(srcCp);
    const ep = permRank([srcEp[0], srcEp[1], srcEp[2], srcEp[3], srcEp[4], srcEp[5], srcEp[6], srcEp[7]]);
    const sp = permRank([srcEp[8] - 8, srcEp[9] - 8, srcEp[10] - 8, srcEp[11] - 8]);
    const e3 = partialRank3(srcEp);
    const c3 = partialRank3(srcCp);
    return [p2Bound(cp, ep, sp, e3, c3), path.slice(), cp, ep, sp, e3, c3];
  }
  function tryPhase2(p1, cp, ep, sp, e3, c3) {
    let bestLen = Math.min(st.bestLen, st.capLen);
    const p2 = phase2SolveBB(cp, ep, sp, e3, c3, bestLen - p1.length);
    if (p2) {
      const combined = simplify(p1.concat(p2));
      if (combined.length < st.bestLen) { st.best = combined; st.bestLen = combined.length; }
    }
    bestLen = Math.min(st.bestLen, st.capLen);
    if (p1.length > 0 && !(p2 && p2.length > 0 && faceOf(p2[0]) === faceOf(p1[p1.length - 1]))) {
      const p2b = phase2SolveBB(cp, ep, sp, e3, c3, bestLen - p1.length + 1, faceOf(p1[p1.length - 1]));
      if (p2b) {
        const combined = simplify(p1.concat(p2b));
        if (combined.length < st.bestLen) { st.best = combined; st.bestLen = combined.length; }
      }
    }
    // Opposite-face junction: phase 2 starting on the face opposite phase
    // 1's last face can still save a move when its second turn is on that
    // last face (opposite faces commute, so simplify merges across).
    bestLen = Math.min(st.bestLen, st.capLen);
    if (p1.length > 0) {
      const lf = faceOf(p1[p1.length - 1]);
      const opp = lf < 3 ? lf + 3 : lf - 3;
      if (!(p2 && p2.length > 1 && faceOf(p2[0]) === opp && faceOf(p2[1]) === lf)) {
        const p2c = phase2SolveBB(cp, ep, sp, e3, c3, bestLen - p1.length + 1, opp);
        if (p2c) {
          const combined = simplify(p1.concat(p2c));
          if (combined.length < st.bestLen) { st.best = combined; st.bestLen = combined.length; }
        }
      }
    }
  }
  let depth = st.depth;
  let bestLen = Math.min(st.bestLen, st.capLen);
  path.length = L1;
  let cTw = fTw[depth], cFl = fFl[depth], cSl = fSl[depth], cCp = fCp[depth], cHv = fHv[depth], cPf = fPf[depth], cE5 = fE5[depth], cC3 = fC3[depth], cE3w = fE3w[depth];
  while (true) {
    if (nodes > nodeBudget) break;
    if (fCnt[depth] === -1) {
      // Enter node.
      if (++nodes > nodeBudget) break;
      if (depth === L1) {
        let leafBound = cornerMin[cCp] > e5Reach[cE5 * 17] ? cornerMin[cCp] : e5Reach[cE5 * 17];
        { const jb = jointReach[(cC3 * E3W_STATES + cE3w) * 17]; if (jb > leafBound) leafBound = jb; }
        if (cHv === 0 && L1 + leafBound - 1 < bestLen) {
            const [h, p1, lcp, lep, lsp, le3, lc3] = leafCoords();
          if (L1 + h - 1 < st.minLeafBound) st.minLeafBound = L1 + h - 1;
          if (L1 + h - 1 <= st.capLen - 2) st.goodLeaves++;
          if (L1 + h - 1 < bestLen) {
            tryPhase2(p1, lcp, lep, lsp, le3, lc3);
            bestLen = Math.min(st.bestLen, st.capLen);
            if (st.bestLen < st.capLen) { st.depth = depth; return nodes; }
          }
        }
        fCnt[depth] = 0; fNext[depth] = 0;
      } else if (cHv > L1 - depth) {
        fCnt[depth] = 0; fNext[depth] = 0;
      } else if (L1 + Math.max(cornerReach[cCp * 17 + Math.min(L1 - depth, 16)], e5Reach[cE5 * 17 + Math.min(L1 - depth, 16)], jointReach[(cC3 * E3W_STATES + cE3w) * 17 + Math.min(L1 - depth, 16)]) - 1 >= bestLen) {
        fCnt[depth] = 0; fNext[depth] = 0;
      } else {
        const rem = L1 - depth - 1;
        const remc = rem < 16 ? rem : 16;
        const twB = cTw * 18, flB = cFl * 18, slB = cSl * 18, cpB = cCp * 18, e5B = cE5 * 18, c3B = cC3 * 18, e3wB = cE3w * 18;
        const ob = obA[depth], tb = tbA[depth], fb = fbA[depth], sb = sbA[depth], hb = hbA[depth], cb = cbA[depth], srt = srtA[depth], eb = ebA[depth], kb = kbA[depth], c3b = c3A[depth], e3wb = e3wA[depth];
        let cnt = 0;
        const allow = ALLOWED[cPf + 1];
        const allowLen = ALLOWED_LEN[cPf + 1];
        for (let ai = 0; ai < allowLen; ai++) {
          const m = allow[ai];
          const ntw = twistMove[twB + m], nfl = flipMove[flB + m], nsl = sliceMove[slB + m];
          const ts = pruneTwistSlice[ntw * 495 + nsl];
          if (ts > rem) continue;
          const fs = pruneFlipSlice[nfl * 495 + nsl];
          if (fs > rem) continue;
          let ch = ts > fs ? ts : fs;
          if (!(rem >= 6 && rem <= EH_APPLY && ch >= rem - 1)) {
            const tf = pruneTwistFlip[ntw * 2048 + nfl];
            if (tf > rem) continue;
            if (tf > ch) ch = tf;
          }
          if (rem >= 6 && rem <= EH_APPLY && ch >= rem - 1) {
            const flB2 = nfl * 16, slB2 = nsl * 16, base2 = twistMinVal[ntw] * 2048;
            let mask2 = twistMinMask[ntw], ck = Infinity;
            while (mask2) { const s2 = 31 - Math.clz32(mask2 & -mask2); const kk = (base2 + (flipConj[flB2 + s2] ^ flipCorr[slB2 + s2])) * 495 + sliceConj[slB2 + s2]; if (kk < ck) ck = kk; mask2 &= mask2 - 1; }
            let ii = (Math.imul(ck, 2654435761) >>> 0) & EH_MASK, ed = 99;
            while (true) { const kkk = ehKeys[ii]; if (kkk === ck + 1) { ed = ehDist[ii]; break; } if (kkk === 0) break; ii = (ii + 1) & EH_MASK; }
            if (ed > rem) continue;
            ch = ed;
          }
                    
          const ncp = cornerMove[cpB + m], ne5 = e5Move[e5B + m];
          let est = cornerReach[ncp * 17 + remc];
          if (L1 + est - 1 >= bestLen) continue;
          { const e5r = e5Reach[ne5 * 17 + remc]; if (e5r > est) est = e5r; }
          if (L1 + est - 1 >= bestLen) continue;
          const nc3 = c3Move18[c3B + m], ne3w = e3wMove[e3wB + m];
          { const jr = jointReach[(nc3 * E3W_STATES + ne3w) * 17 + remc]; if (jr > est) est = jr; }
          if (L1 + est - 1 >= bestLen) continue;
          ob[cnt] = m; tb[cnt] = ntw; fb[cnt] = nfl; sb[cnt] = nsl; hb[cnt] = ch; cb[cnt] = ncp; eb[cnt] = ne5; c3b[cnt] = nc3; e3wb[cnt] = ne3w;
          kb[cnt] = est * 32 + ch;
          cnt++;
        }
        for (let i = 0; i < cnt; i++) srt[i] = i;
        for (let i = 1; i < cnt; i++) {
          const key = srt[i], kv = kb[key];
          let j = i - 1;
          while (j >= 0 && kb[srt[j]] > kv) { srt[j + 1] = srt[j]; j--; }
          srt[j + 1] = key;
        }
        fCnt[depth] = cnt; fNext[depth] = 0;
      }
      if (fCnt[depth] === 0) {
        // Backtrack.
        if (depth === 0) { st.done = true; break; }
        depth--;
        cTw = fTw[depth]; cFl = fFl[depth]; cSl = fSl[depth]; cCp = fCp[depth]; cHv = fHv[depth]; cPf = fPf[depth]; cE5 = fE5[depth]; cC3 = fC3[depth]; cE3w = fE3w[depth];
        continue;
      }
    }
    if (fNext[depth] < fCnt[depth]) {
      const ci = srtA[depth][fNext[depth]++];
      cTw = tbA[depth][ci]; cFl = fbA[depth][ci]; cSl = sbA[depth][ci]; cCp = cbA[depth][ci];
      cHv = hbA[depth][ci]; cPf = FACE_OF[obA[depth][ci]]; cE5 = ebA[depth][ci]; cC3 = c3A[depth][ci]; cE3w = e3wA[depth][ci];
      fTw[depth + 1] = cTw; fFl[depth + 1] = cFl; fSl[depth + 1] = cSl; fCp[depth + 1] = cCp;
      fHv[depth + 1] = cHv; fPf[depth + 1] = cPf; fE5[depth + 1] = cE5; fC3[depth + 1] = cC3; fE3w[depth + 1] = cE3w; fCnt[depth + 1] = -1; fNext[depth + 1] = 0;
      path[depth] = obA[depth][ci];
      depth++;
    } else {
      if (depth === 0) { st.done = true; break; }
      depth--;
      cTw = fTw[depth]; cFl = fFl[depth]; cSl = fSl[depth]; cCp = fCp[depth]; cHv = fHv[depth]; cPf = fPf[depth]; cE5 = fE5[depth]; cC3 = fC3[depth]; cE3w = fE3w[depth];
    }
  }
  st.depth = depth;
  return nodes;
}

function moveName(m) { return FACES[faceOf(m)] + ['', '2', "'"][m % 3]; }

// ---------------------------------------------------------------- main
const WASM_B64 = "AGFzbQEAAAABdgxgJX9/f39/f39/f39/f39/f39/f39/f39/f39/f39/f39/f39/f38AYAABf2ABfwF/YA1/f39/f39/f39/f39/AGADf39/AGADf39/AX9gAn9/AGAAAGAKf39/f39/f39/fwBgBX9/f39/AGABfwBgAn9/AX8DIB8AAQECAwQFAgECBgcIBQcHAgcHAQkHCgoBAgQFBgsEBAUBcAEBAQUGAQGAMIBABgkBfwFBkN2fHQsH4wIaBm1lbW9yeQIAC2luaXRfdGFibGVzAAAIbGVhZl9wdHIAAQpsZWFmX2NvdW50AAIIc2xvdF9wdHIAAw1jcmVhdGVfc2VhcmNoAAQIc2V0X2Jlc3QABQtzdGVwX3NlYXJjaAAGCWhlYXBfYmFzZQAICnNsb3Rfc3RhdHMACQtzZXRfc2NyYXRjaAAKC2J1aWxkX3BydW5lAAsSYnVpbGRfY29ybmVyX3JlYWNoAA4IYnVpbGRfZTUADwtidWlsZF9qb2ludAARC2J1aWxkX2V4YWN0ABIIYnVpbGRfcDIAEwhpbml0X3BkYgAUEGJ1aWxkX2Nvcm5lcl9wZGIAFRBidWlsZF9lZGdlX3RyYW5zABYOYnVpbGRfZWRnZV9iZnMAFwtpZGFfc29sX3B0cgAYCWlkYV9zdGF0cwAZCmNyZWF0ZV9pZGEAGgxzZXRfaWRhX2Jlc3QAHAhzdGVwX2lkYQAdCuGZAh+ZAwBBACABNgK0j4CAAEEAIAA2ArCPgIAAQQAgAjYCuI+AgABBACADNgK8j4CAAEEAIAQ2AsCPgIAAQQAgBTYCxI+AgABBACAGNgLIj4CAAEEAIAc2AsyPgIAAQQAgCDYC0I+AgABBACAJNgLUj4CAAEEAIAo2AtiPgIAAQQAgCzYC3I+AgABBACAMNgLgj4CAAEEAIA02AuSPgIAAQQAgDjYC6I+AgABBACAPNgLsj4CAAEEAIBA2AvCPgIAAQQAgETYC9I+AgABBACASNgL4j4CAAEEAIBQ2AoCQgIAAQQAgEzYC/I+AgABBACAVNgKEkICAAEEAIBY2AoiQgIAAQQAgFzYCjJCAgABBACAYNgKQkICAAEEAIBk2ApSQgIAAQQAgGjYCmJCAgABBACAbNgKckICAAEEAIBw2AqCQgIAAQQAgHTYCpJCAgABBACAeNgKokICAAEEAIB82AqyQgIAAQQAgIDYCsJCAgABBACAhNgK0kICAAEEAICI2AriQgIAAQQAgIzYCvJCAgABBACAkNgLAkICAAAsIAEHQkICAAAsLAEEAKALQzICAAAsQACAAQczQAGxB4MyAgABqC9UEACAAQczQAGwiAEGAzYCAAGpBADYCACAAQfjMgIAAakIANwIAIABB8MyAgABqQsCEvYDw/AA3AgAgAEHszICAAGogDDYCACAAQeTMgIAAakIANwIAIABB4MyAgABqIAE2AgAgAEGEzYCAAGogCi0AADoAACAAQYXNgIAAaiAKLQABOgAAIABBhs2AgABqIAotAAI6AAAgAEGHzYCAAGogCi0AAzoAACAAQYjNgIAAaiAKLQAEOgAAIABBic2AgABqIAotAAU6AAAgAEGKzYCAAGogCi0ABjoAACAAQYvNgIAAaiAKLQAHOgAAIABBjM2AgABqIAstAAA6AAAgAEGNzYCAAGogCy0AAToAACAAQY7NgIAAaiALLQACOgAAIABBj82AgABqIAstAAM6AAAgAEGQzYCAAGogCy0ABDoAACAAQZHNgIAAaiALLQAFOgAAIABBks2AgABqIAstAAY6AAAgAEGTzYCAAGogCy0ABzoAACAAQZTNgIAAaiALLQAIOgAAIABBlc2AgABqIAstAAk6AAAgAEGWzYCAAGogCy0ACjoAACALLQALIQsgAEG404CAAGpBADYCACAAQejSgIAAakF/NgIAIABBmNKAgABqIAg2AgAgAEHI0YCAAGogBzYCACAAQfjQgIAAaiAGNgIAIABBqNCAgABqQX82AgAgAEHYz4CAAGogCTYCACAAQYjPgIAAaiAFNgIAIABBuM6AgABqIAQ2AgAgAEHozYCAAGogAzYCACAAQZjNgIAAaiACNgIAIABBl82AgABqIAs6AAALJQAgAEHM0ABsIgBB8MyAgABqIAI2AgAgAEHszICAAGogATYCAAupLgQyfwF+KH8BfiOAgICAAEEgayIDJICAgIAAQQAhBEEAQQA2AtDMgIAAAkAgAEHM0ABsIgVB6MyAgABqIgYoAgANACAFQfDMgIAAaiIHIAI2AgBBACEEIAVB5MyAgABqIggoAgAhCQJAIAFBAEgNACAFQezMgIAAaigCACIEIAIgBCACSBshCiAAQczQAGwiC0HgzICAAGoiDCAFQeDMgIAAaiINKAIAIg5BAnRqQdgGaiEPIAwgCUECdGoiBUE4aigCACEQIAVBiAFqKAIAIREgBUHYAWooAgAhEiAFQagCaigCACETIAVB+AJqKAIAIRQgBUHIA2ooAgAhFSAFQZgEaigCACEWIAVB6ARqKAIAIRcgBUG4BWooAgAhAiANQSxqIRggC0GI1ICAAGohGSALQeTNAGohGiALQfjMgIAAaiEbIAtB9MyAgABqIRwgC0GZ1ICAAGohHSALQZjUgIAAaiEeIAtBl9SAgABqIR8gC0GW1ICAAGohICALQZXUgIAAaiEhIAtBlNSAgABqISIgC0GT1ICAAGohIyALQZLUgIAAaiEkIAtBkdSAgABqISUgC0GQ1ICAAGohJiALQY/UgIAAaiEnIAtBjtSAgABqISggC0GN1ICAAGohKSALQYzUgIAAaiEqIAtBi9SAgABqISsgC0GK1ICAAGohLCALQYnUgIAAaiEtIA1BJGohLkEAIS9BACEEAkADQAJAAkACQCALIAlBAnQiMGoiMUHo0oCAAGoiMigCACIzQX9GDQAgMUG404CAAGooAgAhBQwBCyAEQQFqITQCQCAEIAFIDQAgNCEEDAULAkACQAJAAkACQAJAAkACQAJAAkACQAJAAkACQAJAAkACQAJAAkACQAJAIA4gCUcNACAUDRIgDkEAKALgj4CAACAXQagKbCACakERbGotAAAiBUEAKALkj4CAACATai0AACIEQQAoAtyPgIAAIBZBEWxqLQAAIgIgBCACSxsiBCAFIARLG2ogCkoNEiADQQhqQQhqIBhBCGooAAA2AgAgAyAuKQIAIjU3AxggAyAYKQAANwMIAkAgDSgCACI2QQBKDQAgL0EebEHQkICAAGoiBUEAOgAAIDVCCIinIQIgNachFAwCC0EAIQRBACgCoJCAgAAhN0EAKAKckICAACE4A0AgA0EIaiA3IBkgBGotAAAiAkEMbGoiBS0AAGotAAAhOSADQQhqIAUtAAFqLQAAIRYgA0EIaiAFLQACai0AACETIANBCGogBS0AA2otAAAhFyADQQhqIAUtAARqLQAAIRUgA0EIaiAFLQAFai0AACEQIANBCGogBS0ABmotAAAhESADQQhqIAUtAAdqLQAAIRIgA0EIaiAFLQAIai0AACE6IANBCGogBS0ACWotAAAhOyADQQhqIAUtAApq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CyADRQ0AIAAgBGohAgNAIAIgAToAACACQQFqIQIgA0F/aiIDDQALCyAAC/IGAQt/QQAoAuSPgIAAIQBBgMV9IQFBACgC2I+AgAAiAiEDA0AgAyAAIAFqIgRBgLsCai0AADoAACADQRFqIARBgbsCai0AADoAACADQSJqIARBgrsCai0AADoAACADQTNqIARBg7sCai0AADoAACADQcQAaiEDIAFBBGoiAQ0ACyACQX9qIQVBACgCvI+AgAAhBkEBIQcDQCAFIAdqIQEgAiEEQQAhCANAQQAhCQJAIAQtAAAiA0UNAAJAIAMgASAGIAhqIgAvAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBAmovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBBGovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBBmovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBCGovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBCmovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBDGovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBDmovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBEGovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBEmovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBFGovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBFmovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBGGovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBGmovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBHGovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBHmovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELAkAgAyABIABBIGovAQBBEWxqLQAAIgpNDQAgCiEDIApFDQELIAMgASAAQSJqLwEAQRFsai0AACIAIAMgAEkbIQkLIARBAWogCToAACAEQRFqIQQgCEEkaiIIQYDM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aiAKai0AACEFCyAAIAU6AAYCQEF/QQAgCxtBASAJG0ECIAwbIgtBf0wNACAAQQhqIAtqLQAAIQYLIAAgBjoAByABIARBJGxqIQ1BACEMA0AgACACIAxBA3RqIgstAAdqLQAAIQkgACALLQAGai0AACEFIAAgCy0ABWotAAAhCiAAIAstAARqLQAAIQcgACALLQADai0AACEIIAAgCy0AAmotAAAhDiAAIAstAAFqLQAAIQ9BACEGAkAgACALLQAAai0AACILQQNPDQAgACALNgIIIABBADYCFEEBIQYLAkAgD0ECSw0AIABBCGogBkECdCILaiAPNgIAIABBFGogC2pBATYCACAGQQFqIQYLAkAgDkECSw0AIABBCGogBkECdCILaiAONgIAIABBFGogC2pBAjYCACAGQQFqIQYLAkAgCEECSw0AIABBCGogBkECdCILaiAINgIAIABBFGogC2pBAzYCACAGQQFqIQYLAkAgB0ECSw0AIABBCGogBkECdCILaiAHNgIAIABBFGogC2pBBDYCACAGQQFqIQYLAkAgCkECSw0AIABBCGogBkECdCILaiAKNgIAIABBFGogC2pBBTYCACAGQQFqIQYLAkAgBUECSw0AIABBCGogBkECdCILaiAFNgIAIABBFGogC2pBBjYCACAGQQFqIQYLAkAgCUECSw0AIABBCGogBkECdCIGaiAJNgIAIABBFGogBmpBBzYCAAsgACgCHEE0bEGMioCAAGooAgAhBSAAKAIYQTRsQYiKgIAAaigCACEKIAAoAhRBNGxBhIqAgABqKAIAIQcgAC0AECELAkBBASAALQAMIgl0IghBf2pBASAALQAIIg50Ig9xIgZFDQADQCAJQX9qIQkgBkF/aiAGcSIGDQALCwJAIAggD3JBfyALdEF/c3EiBkUNAANAIAtBf2ohCyAGQX9qIAZxIgYNAAsLIA0gDEEBdGogCiAHaiAFakEGbCAOQQF0aiAJaiALajsBACAMQQFqIgxBEkcNAAsgA0EDaiEDIARBAWoiBEHQAkcNAAtBACgCyI+AgAAhEEEAKAKgkICAACERQQAhEgNAIABBgAI7ABQgAEECOgAWIAAgAEEUaiASIBJB//8DcUEGbiIJQQZsayIKQf//A3EiC0EBdiIGai0AADoAACASQQZwIQUgEkEGbiEMAkAgC0EDSw0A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IAEgEzYCMCABICI2AiwgASAhNgIoIAEgIDYCJCABIB82AiAgAUKEgICA0AA3AxAgAUKCgICAMDcDCCABQoCAgIAQNwMAQQEhIgJAIB8gIE0NAEEAISIgAUEANgIEIAEgHzYCJAtBAiEfIAFBIGogIkECdCIiciAgNgIAIAEgInJBATYCAAJAIAEoAiQiICAhTA0AIAEgIDYCKCABIAEoAgQ2AghBASEfIAEoAiAiICAhTA0AIAEgIDYCJCABIAEoAgA2AgRBACEfCyABQSBqIB9BAnQiIHIgITYCACABICByQQI2AgAgASgCDCEfAkACQCABKAIoIiAgASgCLCIhSg0AQQMhIAwBCyABICA2AiwgASABKAIINgIMQQIhICABKAIkIiIgIUwNACABICI2AiggASABKAIENgIIQQEhICABKAIgIiIgIUwNACABICI2AiQgASABKAIANgIEQQAhIAsgAUEgaiAgQQJ0IiByICE2AgAgASAgciAfNgIAQQQhIAJAIAEoAiwiISATTA0AIAEgITYCMCABIAEoAgw2AhBBAyEgIAEoAigiISATTA0AIAEgITYCLCABIAEoAgg2AgxBAiEgIAEoAiQiISATTA0AIAEgITYCKCABIAEoAgQ2AghBASEgIAEoAiAiISATTA0AIAEgITYCJCABIAEoAgA2AgRBACEgCyABQaAHaiAdakGwA2ohISABQSBqICBBAnQiIGogEzYCACABICBqQQQ2AgAgASgCFCEfAkACQCABKAIwIiAgASgCNCITSg0AQQUhIAwBCyABICA2AjQgASABKAIQNgIUQQQhICABKAIsIiIgE0wNACABICI2AjAgASABKAIMNgIQQQMhICABKAIoIiIgE0wNACABICI2AiwgASABKAIINgIMQQIhICABKAIkIiIgE0wNACABICI2AiggASABKAIENgIIQQEhICABKAIgIiIgE0wNACABICI2AiQgASABKAIANgIEQQAhIAsgASAgQQJ0IiBqIB82AgAgAUEgaiAgaiATNgIAICEgASkDADcDACAhQQhqIAEpAwg3AwAgIUEQaiABQRBqIiIpAwA3AwAgHiABKAI0IiNBNGxBmIqAgABqKAIAIAEoAjAiJEE0bEGUioCAAGooAgAgASgCLCIlQTRsQZCKgIAAaigCACABKAIoIiZBNGxBjIqAgABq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AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAgAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAMAAAADAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAEAAAABgAAAAQAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAABQAAAAoAAAAKAAAABQAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAYAAAAPAAAAFAAAAA8AAAAGAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAHAAAAFQAAACMAAAAjAAAAFQAAAAcAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAACAAAABwAAAA4AAAARgAAADgAAAAcAAAACAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAkAAAAkAAAAVAAAAH4AAAB+AAAAVAAAACQAAAAJAAAAAQAAAAAAAAAAAAAAAAAAAAEAAAAKAAAALQAAAHgAAADSAAAA/AAAANIAAAB4AAAALQAAAAoAAAABAAAAAAAAAAAAAAABAAAACwAAADcAAAClAAAASgEAAM4BAADOAQAASgEAAKUAAAA3AAAACwAAAAEAAAAAAAAAAQAAAAwAAABCAAAA3AAAAO8BAAAYAwAAnAMAABgDAADvAQAA3AAAAEIAAAAMAAAAAQAAAAC8AwRuYW1lAAwLc2VhcmNoLndhc20BhgMfAAtpbml0X3RhYmxlcwEIbGVhZl9wdHICCmxlYWZfY291bnQDCHNsb3RfcHRyBA1jcmVhdGVfc2VhcmNoBQhzZXRfYmVzdAYLc3RlcF9zZWFyY2gHDHBhcnRpYWxSYW5rMwgJaGVhcF9iYXNlCQpzbG90X3N0YXRzCgtzZXRfc2NyYXRjaAsLYnVpbGRfcHJ1bmUMB2Jmc1BhaXINBm1lbXNldA4SYnVpbGRfY29ybmVyX3JlYWNoDwhidWlsZF9lNRAHZTVPZkVwQxELYnVpbGRfam9pbnQSC2J1aWxkX2V4YWN0EwhidWlsZF9wMhQIaW5pdF9wZGIVEGJ1aWxkX2Nvcm5lcl9wZGIWEGJ1aWxkX2VkZ2VfdHJhbnMXDmJ1aWxkX2VkZ2VfYmZzGAtpZGFfc29sX3B0chkJaWRhX3N0YXRzGgpjcmVhdGVfaWRhGwxlZGdlU2V0Qm91bmQcDHNldF9pZGFfYmVzdB0Ic3RlcF9pZGEeDWlkYUNoaWxkRnJhbWUHEgEAD19fc3RhY2tfcG9pbnRlcgkKAQAHLnJvZGF0YQA4CXByb2R1Y2VycwEMcHJvY2Vzc2VkLWJ5AQxVYnVudHUgY2xhbmcRMTguMS4zICgxdWJ1bnR1MSkALA90YXJnZXRfZmVhdHVyZXMCKw9tdXRhYmxlLWdsb2JhbHMrCHNpZ24tZXh0";
let wasm = null;
let wasmMem = null;
let wasmScratch = 0;
let nextSlot = 0;
let idaSlotNext = 0;
buildMoveTables(); buildConjTables();
for (let cIdx = 0; cIdx < 40320; cIdx++) for (let mi = 0; mi < 10; mi++) cornerMove2[cIdx * 10 + mi] = cornerMove[cIdx * 18 + PHASE2_MOVES[mi]];
buildPartialMoves();
if (!initWasm()) jsBuildAll();

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const results = new Map();
for (const id of readdirSync(I).sort()) {
  try {
    const raw = readFileSync(join(I, id, 'cube.txt'), 'utf8');
    const cube = parseFacelets(raw);
    if (!cube) continue;
    if (isSolved(cube)) { results.set(id, { cube, best: [], variants: [] }); continue; }
    const variants = buildVariants(cube, raw.trim());
    let best = null;
    for (const v of variants) {
      const mapped = mapBackVariant(cube, v);
      if (mapped && (!best || mapped.length < best.length)) best = mapped;
    }
    if (!best) {
      nodes = 0;
      nodeBudget = 30000000;
      best = solveBasic(cube) ?? [];
    }
    results.set(id, { cube, best, variants });
  } catch (e) {
    // Leave unanswered only if the input itself is unreadable; a parsed
    // cube always gets a solution from the fallback path.
  }
}
// Screening stage: resumable searches at phase-1 lengths up to 11 run to
// completion (cheap) for every variant. Deep stages continue these same
// searches instead of re-exploring.

// ---- WASM engines ----
// The resumable phase-1 level search, the startup table builders, the
// pattern databases and an IDA* optimal search also run as a small
// WebAssembly module (C source compiled offline; the binary is embedded
// below). The level search mirrors the JS search exactly (same tables,
// bounds, node counting) and emits promising G1 leaves to JS, which runs
// phase 2 and reports the improved totals back. If instantiation fails
// for any reason the JS tables and search above are used unchanged.


function initWasm() {
  try {
    const bytes = Buffer.from(WASM_B64, 'base64');
    const mod = new WebAssembly.Module(bytes);
    const inst = new WebAssembly.Instance(mod, {});
    wasm = inst.exports;
    wasmMem = wasm.memory;
    let off = wasm.heap_base();
    const pending = [];
    const put = (arr) => {
      off = (off + 7) & ~7;
      const p = off;
      pending.push([p, arr]);
      off += arr.byteLength;
      return p;
    };
    const alloc = (Ctor, len) => {
      off = (off + 7) & ~7;
      const p = off;
      off += len * Ctor.BYTES_PER_ELEMENT;
      return p;
    };
    const pTw = put(twistMove), pFl = put(flipMove), pSl = put(sliceMove), pCp = put(cornerMove);
    const pE5 = alloc(Uint32Array, E5_STATES * 18), pC3 = alloc(Uint16Array, 336 * 18), pE3w = alloc(Uint16Array, E3W_STATES * 18);
    const pTS = alloc(Uint8Array, 2187 * 495), pFS = alloc(Uint8Array, 2048 * 495), pTF = alloc(Uint8Array, 2187 * 2048);
    const pCR = alloc(Uint8Array, 40320 * 17), pER = alloc(Uint8Array, E5_STATES * 17), pJR = alloc(Uint8Array, 336 * E3W_STATES * 17), pCM = alloc(Uint8Array, 40320);
    const pEhK = alloc(Uint32Array, EH_CAP), pEhD = alloc(Uint8Array, EH_CAP);
    const pTwV = put(twistMinVal), pTwM = put(twistMinMask), pFlC = put(flipConj), pFlR = put(flipCorr), pSlC = put(sliceConj);
    const pCS = alloc(Uint8Array, 40320 * 24), pUS = alloc(Uint8Array, 40320 * 24), pCE = alloc(Uint8Array, 40320 * 336), pUC = alloc(Uint8Array, 40320 * 336);
    const pp2K = alloc(Uint32Array, P2_CAP), pp2T = alloc(Uint8Array, P2_CAP);
    const mCp = new Uint8Array(18 * 8), mEp = new Uint8Array(18 * 12);
    for (let m = 0; m < 18; m++) {
      for (let i = 0; i < 8; i++) mCp[m * 8 + i] = MOVE[m].cp[i];
      for (let i = 0; i < 12; i++) mEp[m * 12 + i] = MOVE[m].ep[i];
    }
    const pmCp = put(mCp), pmEp = put(mEp);
    const pCp2 = put(cornerMove2), pUd = put(udEdgeMove), pSp = put(slicePermMove), pE3 = put(edge3Move), pC3m = put(corner3Move);
    const pp2Par = alloc(Uint32Array, P2_CAP), pp2Mov = alloc(Uint8Array, P2_CAP), pp2Dis = alloc(Uint8Array, P2_CAP);
    const pScratch = alloc(Uint32Array, 16000000);
    const pCpdb = alloc(Uint8Array, 40320 * 2187), pEpdbA = alloc(Uint8Array, 924 * 720 * 64), pEpdbB = alloc(Uint8Array, 924 * 720 * 64);
    const mCo = new Uint8Array(18 * 8), mEo = new Uint8Array(18 * 12);
    for (let m = 0; m < 18; m++) {
      for (let i = 0; i < 8; i++) mCo[m * 8 + i] = MOVE[m].co[i];
      for (let i = 0; i < 12; i++) mEo[m * 12 + i] = MOVE[m].eo[i];
    }
    const pmCo = put(mCo), pmEo = put(mEo);
    wasmScratch = (off + 7) & ~7;
    const needBytes = wasmScratch + 1024;
    if (needBytes > wasmMem.buffer.byteLength) {
      wasmMem.grow(Math.ceil((needBytes - wasmMem.buffer.byteLength) / 65536));
    }
    for (const [p, arr] of pending) new arr.constructor(wasmMem.buffer, p, arr.length).set(arr);
    wasm.init_tables(pTw, pFl, pSl, pCp, pE5, pC3, pE3w, pTS, pFS, pTF, pCR, pER, pJR, pCM,
      pEhK, pEhD, pTwV, pTwM, pFlC, pFlR, pSlC, pCS, pUS, pCE, pUC, pp2K, pp2T, pmCp, pmEp,
      pCp2, pUd, pSp, pE3, pC3m, pp2Par, pp2Mov, pp2Dis);
    wasm.set_scratch(pScratch, 16000000);
    wasm.init_pdb(pCpdb, pEpdbA, pEpdbB, pmCo, pmEo);
    wasm.build_prune();
    wasm.build_corner_reach();
    wasm.build_e5();
    wasm.build_joint();
    wasm.build_exact();
    p2Count = wasm.build_p2();
    // Pattern-database builds are skipped: at roughly 12 s of startup
    // they cost more search nodes than the IDA* stage they feed can
    // repay on cubes whose incumbent is still 19 or more (the PDB bound
    // sits near 12 there, so the IDA* tree explodes). The budget goes
    // to deeper two-phase stages instead.
    const buf = wasmMem.buffer;
    pruneTwistSlice = new Uint8Array(buf, pTS, 2187 * 495);
    pruneFlipSlice = new Uint8Array(buf, pFS, 2048 * 495);
    pruneTwistFlip = new Uint8Array(buf, pTF, 2187 * 2048);
    pruneCornerSlice = new Uint8Array(buf, pCS, 40320 * 24);
    pruneUdEdgeSlice = new Uint8Array(buf, pUS, 40320 * 24);
    pruneCornerEdge3 = new Uint8Array(buf, pCE, 40320 * 336);
    pruneUdEdgeCorner3 = new Uint8Array(buf, pUC, 40320 * 336);
    cornerMin = new Uint8Array(buf, pCM, 40320);
    cornerReach = new Uint8Array(buf, pCR, 40320 * 17);
    e5Move = new Uint32Array(buf, pE5, E5_STATES * 18);
    e5Reach = new Uint8Array(buf, pER, E5_STATES * 17);
    c3Move18 = new Uint16Array(buf, pC3, 336 * 18);
    e3wMove = new Uint16Array(buf, pE3w, E3W_STATES * 18);
    jointReach = new Uint8Array(buf, pJR, 336 * E3W_STATES * 17);
    ehKeys = new Uint32Array(buf, pEhK, EH_CAP);
    ehDist = new Uint8Array(buf, pEhD, EH_CAP);
    p2Keys32V = new Uint32Array(buf, pp2K, P2_CAP);
    p2TagV = new Uint8Array(buf, pp2T, P2_CAP);
    p2Parent = new Uint32Array(buf, pp2Par, P2_CAP);
    p2Move = new Uint8Array(buf, pp2Mov, P2_CAP);
    p2Dist = new Uint8Array(buf, pp2Dis, P2_CAP);
    return true;
  } catch (e) {
    wasm = null;
    return false;
  }
}
function jsBuildAll() {
  pruneTwistSlice = new Uint8Array(2187 * 495).fill(255);
  pruneFlipSlice = new Uint8Array(2048 * 495).fill(255);
  pruneTwistFlip = new Uint8Array(2187 * 2048).fill(255);
  pruneCornerSlice = new Uint8Array(40320 * 24).fill(255);
  pruneUdEdgeSlice = new Uint8Array(40320 * 24).fill(255);
  pruneCornerEdge3 = new Uint8Array(40320 * 336).fill(255);
  pruneUdEdgeCorner3 = new Uint8Array(40320 * 336).fill(255);
  cornerMin = new Uint8Array(40320);
  cornerReach = new Uint8Array(40320 * 17);
  e5Move = new Uint32Array(E5_STATES * 18);
  e5Reach = new Uint8Array(E5_STATES * 17);
  c3Move18 = new Uint16Array(336 * 18);
  e3wMove = new Uint16Array(E3W_STATES * 18);
  jointReach = new Uint8Array(336 * E3W_STATES * 17);
  ehKeys = new Uint32Array(EH_CAP);
  ehDist = new Uint8Array(EH_CAP);
  p2Keys = new Float64Array(P2_CAP).fill(-1);
  p2Parent = new Uint32Array(P2_CAP);
  p2Move = new Uint8Array(P2_CAP);
  p2Dist = new Uint8Array(P2_CAP);
  buildPruningTables();
  buildPhase2Table();
  buildCornerReach();
  buildEdge5();
  buildJointReach();
  buildExactH1();
}
function wasmStats(si) {
  const p = wasm.slot_stats(si);
  const dv = new DataView(wasmMem.buffer);
  return {
    done: dv.getInt32(p, true) !== 0,
    minLeafBound: dv.getInt32(p + 4, true),
    goodLeaves: dv.getInt32(p + 8, true),
    spent: dv.getUint32(p + 12, true) + dv.getUint32(p + 16, true) * 4294967296,
  };
}
function tryPhase2Into(holder, p1, cp, ep, sp, e3, c3, h) {
  let bestLen = Math.min(holder.bestLen, holder.capLen);
  const p2 = phase2SolveBB(cp, ep, sp, e3, c3, bestLen - p1.length, -1);
  if (p2) {
    const combined = simplify(p1.concat(p2));
    if (combined.length < holder.bestLen) { holder.best = combined; holder.bestLen = combined.length; }
  }
  bestLen = Math.min(holder.bestLen, holder.capLen);
  if (p1.length > 0 && !(p2 && p2.length > 0 && faceOf(p2[0]) === faceOf(p1[p1.length - 1]))) {
    const p2b = phase2SolveBB(cp, ep, sp, e3, c3, bestLen - p1.length + 1, faceOf(p1[p1.length - 1]));
    if (p2b) {
      const combined = simplify(p1.concat(p2b));
      if (combined.length < holder.bestLen) { holder.best = combined; holder.bestLen = combined.length; }
    }
  }
  bestLen = Math.min(holder.bestLen, holder.capLen);
  if (p1.length > 0) {
    const lf = faceOf(p1[p1.length - 1]);
    const opp = lf < 3 ? lf + 3 : lf - 3;
    if (!(p2 && p2.length > 1 && faceOf(p2[0]) === opp && faceOf(p2[1]) === lf)) {
      const p2c = phase2SolveBB(cp, ep, sp, e3, c3, bestLen - p1.length + 1, opp);
      if (p2c) {
        const combined = simplify(p1.concat(p2c));
        if (combined.length < holder.bestLen) { holder.best = combined; holder.bestLen = combined.length; }
      }
    }
  }
}
function stepVariantWasm(r, v, L1, allowance) {
  if (!v.slots) v.slots = {};
  if (!v.holder) v.holder = { best: v.sol, bestLen: v.sol.length, capLen: r.best.length };
  v.holder.capLen = r.best.length;
  let si = v.slots[L1];
  if (si === undefined) {
    si = nextSlot++;
    v.slots[L1] = si;
    const cube = v.vcube;
    const u8 = new Uint8Array(wasmMem.buffer);
    for (let i = 0; i < 8; i++) u8[wasmScratch + i] = cube.cp[i];
    for (let i = 0; i < 12; i++) u8[wasmScratch + 64 + i] = cube.ep[i];
    const tw = twistOf(cube), fl = flipOf(cube), sl = sliceOf(cube);
    wasm.create_search(si, L1, tw, fl, sl, cornerPermOf(cube), e5Of(cube),
      partialRank3(cube.cp), e3wOfEp(cube.ep), h1(tw, fl, sl), wasmScratch, wasmScratch + 64, v.holder.bestLen);
  }
  let nodes = 0;
  const capLen0 = r.best.length;
  const dv = new DataView(wasmMem.buffer);
  const lp = wasm.leaf_ptr();
  while (nodes < allowance) {
    wasm.set_best(si, v.holder.bestLen, r.best.length);
    const spentNow = wasm.step_search(si, allowance - nodes, r.best.length);
    nodes += spentNow;
    const lc = wasm.leaf_count();
    for (let i = 0; i < lc; i++) {
      const base = lp + i * 30;
      const p1 = [];
      for (let j = 0; j < L1; j++) p1.push(dv.getUint8(base + j));
      const cp = dv.getUint16(base + 18, true), ep = dv.getUint16(base + 20, true);
      const e3 = dv.getUint16(base + 22, true), c3 = dv.getUint16(base + 24, true);
      const sp = dv.getUint8(base + 26), h = dv.getUint8(base + 27);
      tryPhase2Into(v.holder, p1, cp, ep, sp, e3, c3, h);
    }
    v.holder.capLen = r.best.length;
    if (lc === 0 || spentNow === 0) break;
    if (v.holder.bestLen < capLen0) break;
    if (wasmStats(si).done) break;
  }
  const stats = wasmStats(si);
  if (!v.ls) v.ls = {};
  v.ls[L1] = { done: stats.done, minLeafBound: stats.minLeafBound, goodLeaves: stats.goodLeaves, spent: stats.spent };
  if (stats.minLeafBound < v.minLeafBound) v.minLeafBound = stats.minLeafBound;
  if (v.holder.bestLen < v.sol.length) {
    v.sol = v.holder.best;
    const mapped = mapBackVariant(r.cube, v);
    if (mapped) {
      v.mappedLen = mapped.length;
      if (mapped.length < r.best.length) r.best = mapped;
    }
  }
  return nodes;
}
// IDA* with pattern-database bounds: escapes the two-phase restriction on
// cubes whose best two-phase solution is still long.
function runIda(r, budget) {
  const si = idaSlotNext++;
  const u8 = new Uint8Array(wasmMem.buffer);
  const c = r.cube;
  for (let i = 0; i < 8; i++) { u8[wasmScratch + i] = c.cp[i]; u8[wasmScratch + 8 + i] = c.co[i]; }
  for (let i = 0; i < 12; i++) { u8[wasmScratch + 16 + i] = c.ep[i]; u8[wasmScratch + 28 + i] = c.eo[i]; }
  wasm.create_ida(si, wasmScratch, r.best.length);
  const dv = new DataView(wasmMem.buffer);
  // IDA* only pays off when the pattern-database bound is already close
  // to the incumbent; with a wide gap the tree explodes before reaching
  // a better solution.
  const rootBound = dv.getInt32(wasm.ida_stats(si) + 24, true);
  if (r.best.length - rootBound > 6) return 0;
  let spent = 0;
  while (spent < budget) {
    const n = wasm.step_ida(si, Math.min(1000000, budget - spent));
    spent += n;
    const sp = wasm.ida_stats(si);
    const done = dv.getInt32(sp, true) !== 0;
    const found = dv.getInt32(sp + 4, true) !== 0;
    if (found) {
      const lp = wasm.ida_sol_ptr();
      const len = dv.getInt32(lp, true);
      const sol = [];
      for (let i = 0; i < len; i++) sol.push(dv.getInt32(lp + 4 + i * 4, true));
      if (len < r.best.length) r.best = sol;
      break;
    }
    if (done || n === 0) break;
  }
  return spent;
}

function stepVariant(r, v, L1, allowance) {
  if (wasm) return stepVariantWasm(r, v, L1, allowance);
  if (!v.ls) v.ls = {};
  let st = v.ls[L1];
  if (!st) { st = createLevelSearch(v.vcube, v.sol, L1); v.ls[L1] = st; }
  if (st.done) return 0;
  const beforeLen = st.bestLen;
  const spent = levelSearchStep(st, allowance, r.best.length);
  st.spent += spent;
  v.sol = st.best;
  if (st.minLeafBound < v.minLeafBound) v.minLeafBound = st.minLeafBound;
  if (st.bestLen < beforeLen) {
    const mapped = mapBackVariant(r.cube, v);
    if (mapped) {
      v.mappedLen = mapped.length;
      if (mapped.length < r.best.length) r.best = mapped;
    }
  }
  return spent;
}
function h1Start(v) {
  if (v.h1s === undefined) v.h1s = h1(twistOf(v.vcube), flipOf(v.vcube), sliceOf(v.vcube));
  return v.h1s;
}
for (const r of results.values()) {
  if (r.best.length === 0) continue;
  const ordered = r.variants.slice().sort((a, b) => a.sol.length - b.sol.length);
  for (const v of ordered) {
    for (let L1 = Math.max(7, h1Start(v)); L1 <= 11; L1++) stepVariant(r, v, L1, 1200000);
  }
}
// Deep stages: round-robin slices over (cube, variant, phase-1 length)
// tasks, re-sorted every round by cube hardness, then the task's best
// leaf bound so far. Lengths 12 and 13 run first; length 14 and 15
// follow for cubes still hard. Completed searches drop out.
function cubeLB(r) {
  let lb = 999;
  for (const v of r.variants) if (v.minLeafBound < lb) lb = v.minLeafBound;
  return lb;
}
// Score gain of shortening a solution from m to m-1 moves, at par 15 (the
// middle of the 14..16 par range; par itself is not observable).
function moveGain(m) {
  const pts = (x) => 200 + 800 * Math.min(1, (15 / x) ** 2);
  return pts(m - 1) - pts(m);
}
function cubePriority(r) {
  const gap = r.best.length - cubeLB(r);
  const gapW = gap >= 2 ? 1 : gap === 1 ? 0.7 : 0.5;
  const hardW = r.best.length >= 20 ? 1.6 : r.best.length >= 19 ? 1.3 : 1;
  return moveGain(r.best.length) * gapW * hardW;
}
// A variant is worth deep budget only while its best leaf bound can still
// beat the cube's current solution (slack allows one bound step of doubt).
function variantWorthy(v, r, slack) {
  return v.minLeafBound <= r.best.length - 1 + slack;
}
function allTasks(levels, cubeFilter, slack) {
  const tasks = [];
  for (const r of results.values()) {
    if (r.best.length === 0 || !cubeFilter(r)) continue;
    for (const v of r.variants) {
      if (!variantWorthy(v, r, slack)) continue;
      for (const L1 of levels) {
        if (L1 >= Math.max(9, h1Start(v))) tasks.push({ r, v, L1 });
      }
    }
  }
  return tasks;
}
function taskKey(t) {
  const st = t.v.ls && t.v.ls[t.L1];
  return [-(t.r.best.length), st ? st.minLeafBound : 999, t.L1];
}
function runExploit(tasks, pool, slice) {
  let progress = true;
  while (pool > 0 && progress) {
    progress = false;
    tasks.sort((a, b) => {
      const ka = taskKey(a), kb = taskKey(b);
      return (ka[0] - kb[0]) || (ka[1] - kb[1]) || (ka[2] - kb[2]);
    });
    for (const t of tasks) {
      if (pool <= 0) break;
      const { r, v, L1 } = t;
      if (L1 > r.best.length) continue;
      if (v.ls && v.ls[L1] && v.ls[L1].done) continue;
      const spent = stepVariant(r, v, L1, Math.min(slice, pool));
      if (spent > 0) { pool -= spent; progress = true; }
    }
  }
  return pool;
}
// Deep-tree cost grows roughly tenfold per level, so the finished L13
// tree size predicts the L14/L15 cost. Rank deep tasks by expected score
// gain per predicted million nodes; variants that already produced good
// L13 leaves convert deep trees at a higher rate and are weighted up.
function deepKey(t) {
  const l13 = t.v.ls && t.v.ls[13] ? t.v.ls[13].spent : 500000;
  const gl13 = t.v.ls && t.v.ls[13] ? t.v.ls[13].goodLeaves : 0;
  const predicted = Math.max(1, l13 / 500000) * (t.L1 === 15 ? 8 : 1);
  const signal = 1 + 0.5 * Math.min(gl13, 4);
  return [-(cubePriority(t.r) * signal / predicted), t.v.minLeafBound, t.L1];
}
// Sequential completion: deep trees only pay off when finished, so spend
// on one task at a time (re-ranking after each) instead of round-robin.
function runSequential(tasks, pool, perTaskCap) {
  while (pool > 0) {
    tasks.sort((a, b) => {
      const ka = deepKey(a), kb = deepKey(b);
      return (ka[0] - kb[0]) || (ka[1] - kb[1]) || (ka[2] - kb[2]);
    });
    let acted = false;
    for (const t of tasks) {
      if (pool <= 0) break;
      const { r, v, L1 } = t;
      if (L1 > r.best.length) continue;
      if (v.ls && v.ls[L1] && v.ls[L1].done) continue;
      let spentTask = 0;
      while (pool > 0 && spentTask < perTaskCap) {
        const spent = stepVariant(r, v, L1, Math.min(1000000, pool, perTaskCap - spentTask));
        if (spent <= 0) break;
        pool -= spent; spentTask += spent; acted = true;
        if (v.ls[L1] && v.ls[L1].done) break;
      }
      if (acted) break;
    }
    if (!acted) break;
  }
  return pool;
}
const gapOf = (r) => r.best.length - cubeLB(r);
// Strict level order with a probing pass first: short slices refresh every
// variant's leaf bound, then completion slices go to the variants whose
// refreshed bound actually beats their cube.
let poolLeft = runExploit(allTasks([12, 13], (r) => gapOf(r) >= 1, 2), POOL_B, 2000000);
poolLeft = runExploit(allTasks([13, 14], (r) => r.best.length >= 17 && gapOf(r) >= 1, 2), POOL_C + poolLeft, 2000000);
poolLeft = runExploit(allTasks([14, 15], (r) => r.best.length >= 18 && gapOf(r) >= 1, 2), POOL_D + poolLeft, 1000000);
poolLeft = runExploit(allTasks([14, 15, 16], (r) => r.best.length >= 19, 99), POOL_E + poolLeft, 2000000);
poolLeft = runSequential(allTasks([14, 15, 16, 17], (r) => r.best.length >= 19, 99), POOL_F + poolLeft, 12000000);
runSequential(allTasks([12, 13, 14, 15, 16, 17], () => true, 99), poolLeft, 12000000);
for (const id of readdirSync(I).sort()) {
  const r = results.get(id);
  let text = '';
  if (r) {
    text = r.best.map(moveName).join(' ');
    if (text) text += '\n';
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), text === '' ? '\n' : text);
}

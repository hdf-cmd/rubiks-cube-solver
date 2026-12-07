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
const BINOM12 = (() => {
  const b = [];
  for (let n = 0; n < 13; n++) { b.push(new Array(13).fill(0)); b[n][0] = 1; }
  for (let n = 1; n < 13; n++) for (let k = 1; k <= n; k++) b[n][k] = b[n - 1][k - 1] + b[n - 1][k];
  return b;
})();
// Rank of the four tracked cubies (values 0..3) in a permutation array.
function partialRank4(arr) {
  const pos = [], ord = [];
  for (let i = 0; i < arr.length; i++) if (arr[i] < 4) { pos.push(i); ord.push(arr[i]); }
  let comb = 0;
  for (let i = 0; i < 4; i++) comb += BINOM12[pos[i]][i + 1];
  let pr = 0;
  for (let i = 0; i < 4; i++) {
    let c = 0;
    for (let j = i + 1; j < 4; j++) if (ord[j] < ord[i]) c++;
    pr = pr * (4 - i) + c;
  }
  return comb * 24 + pr;
}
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
const POOL_B = 13000000;
const POOL_C = 5000000;
const POOL_E = 3000000;
const POOL_D = 4000000;
const POOL_L15P = 2500000;
const POOL_F = 500000;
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
const WASM_B64 = "AGFzbQEAAAABfAxgKX9/f39/f39/f39/f39/f39/f39/f39/f39/f39/f39/f39/f39/f39/AGAAAX9gAX8Bf2APf39/f39/f39/f39/f39/AGADf39/AGADf39/AX9gAn9/AGAAAGAKf39/f39/f39/fwBgBX9/f39/AGABfwBgAn9/AX8DISAAAQECAwQFAgECBgcIBQcHAgcEBwEJBwoKAQIEBQYLBAQFAXABAQEFBAEAtgcGCQF/AUHApdUdCwfjAhoGbWVtb3J5AgALaW5pdF90YWJsZXMAAAhsZWFmX3B0cgABCmxlYWZfY291bnQAAghzbG90X3B0cgADDWNyZWF0ZV9zZWFyY2gABAhzZXRfYmVzdAAFC3N0ZXBfc2VhcmNoAAYJaGVhcF9iYXNlAAgKc2xvdF9zdGF0cwAJC3NldF9zY3JhdGNoAAoLYnVpbGRfcHJ1bmUACxJidWlsZF9jb3JuZXJfcmVhY2gADghidWlsZF9lNQAPC2J1aWxkX2pvaW50ABELYnVpbGRfZXhhY3QAEwhidWlsZF9wMgAUCGluaXRfcGRiABUQYnVpbGRfY29ybmVyX3BkYgAWEGJ1aWxkX2VkZ2VfdHJhbnMAFw5idWlsZF9lZGdlX2JmcwAYC2lkYV9zb2xfcHRyABkJaWRhX3N0YXRzABoKY3JlYXRlX2lkYQAbDHNldF9pZGFfYmVzdAAdCHN0ZXBfaWRhAB4KmrYCIK8DAEEAIAE2AsSPgIAAQQAgADYCwI+AgABBACACNgLIj4CAAEEAIAM2AsyPgIAAQQAgBDYC0I+AgABBACAFNgLUj4CAAEEAIAY2AtiPgIAAQQAgBzYC3I+AgABBACAINgLgj4CAAEEAIAk2AuSPgIAAQQAgCjYC6I+AgABBACALNgLsj4CAAEEAIA02AvCPgIAAQQAgDjYC9I+AgABBACAPNgL4j4CAAEEAIBA2AvyPgIAAQQAgETYCgJCAgABBACASNgKEkICAAEEAIBM2AoiQgIAAQQAgFTYCkJCAgABBACAUNgKMkICAAEEAIBY2ApSQgIAAQQAgFzYCmJCAgABBACAYNgKckICAAEEAIBk2AqCQgIAAQQAgGjYCpJCAgABBACAbNgKokICAAEEAIBw2AqyQgIAAQQAgHTYCsJCAgABBACAeNgK0kICAAEEAIB82AriQgIAAQQAgIDYCvJCAgABBACAhNgLAkICAAEEAICI2AsSQgIAAQQAgIzYCyJCAgABBACAkNgLMkICAAEEAICU2AtCQgIAAQQAgJjYC1JCAgABBACAnNgLYkICAAAsIAEHgkICAAAsLAEEAKALgzICAAAsQACAAQYzdAGxB8MyAgABqC/EEACAAQYzdAGwiAEGQzYCAAGpBADYCACAAQYjNgIAAakIANwIAIABBgM2AgABqQsCEvYDw/AA3AgAgAEH8zICAAGogDjYCACAAQfTMgIAAakIANwIAIABB8MyAgABqIAE2AgAgAEGUzYCAAGogDC0AADoAACAAQZXNgIAAaiAMLQABOgAAIABBls2AgABqIAwtAAI6AAAgAEGXzYCAAGogDC0AAzoAACAAQZjNgIAAaiAMLQAEOgAAIABBmc2AgABqIAwtAAU6AAAgAEGazYCAAGogDC0ABjoAACAAQZvNgIAAaiAMLQAHOgAAIABBnM2AgABqIA0tAAA6AAAgAEGdzYCAAGogDS0AAToAACAAQZ7NgIAAaiANLQACOgAAIABBn82AgABqIA0tAAM6AAAgAEGgzYCAAGogDS0ABDoAACAAQaHNgIAAaiANLQAFOgAAIABBos2AgABqIA0tAAY6AAAgAEGjzYCAAGogDS0ABzoAACAAQaTNgIAAaiANLQAIOgAAIABBpc2AgABqIA0tAAk6AAAgAEGmzYCAAGogDS0ACjoAACANLQALIQ0gAEHo1ICAAGpBADYCACAAQZjUgIAAakF/NgIAIABByNOAgABqIAo2AgAgAEH40oCAAGogCTYCACAAQajSgIAAaiAINgIAIABB2NGAgABqIAc2AgAgAEGI0YCAAGogBjYCACAAQbjQgIAAakF/NgIAIABB6M+AgABqIAs2AgAgAEGYz4CAAGogBTYCACAAQcjOgIAAaiAENgIAIABB+M2AgABqIAM2AgAgAEGozYCAAGogAjYCACAAQafNgIAAaiANOgAACyUAIABBjN0AbCIAQYDNgIAAaiACNgIAIABB/MyAgABqIAE2AgALnC8EM38Bfih/AX4jgICAgABBIGsiAySAgICAAEEAIQRBAEEANgLgzICAAAJAIABBjN0AbCIFQfjMgIAAaiIGKAIADQAgBUGAzYCAAGoiByACNgIAQQAhBCAFQfTMgIAAaiIIKAIAIQkCQCABQQBIDQAgBUH8zICAAGooAgAiBCACIAQgAkgbIQogAEGM3QBsIgtB8MyAgABqIgwgBUHwzICAAGoiDSgCACIOQQJ0akH4B2ohDyAMIAlBAnRqIgVBOGooAgAhECAFQYgBaigCACERIAVB2AFqKAIAIRIgBUGoAmooAgAhEyAFQfgCaigCACEUIAVByANqKAIAIRUgBUGYBGooAgAhFiAFQYgGaigCACEXIAVB2AZqKAIAIQIgDUEsaiEYIA5BfmohGSALQbjVgIAAaiEaIAtBpNoAaiEbIAtBiM2AgABqIRwgC0GEzYCAAGohHSALQcnVgIAAaiEeIAtByNWAgABqIR8gC0HH1YCAAGohICALQcbVgIAAaiEhIAtBxdWAgABqISIgC0HE1YCAAGohIyALQcPVgIAAaiEkIAtBwtWAgABqISUgC0HB1YCAAGohJiALQcDVgIAAaiEnIAtBv9WAgABqISggC0G+1YCAAGohKSALQb3VgIAAaiEqIAtBvNWAgABqISsgC0G71YCAAGohLCALQbrVgIAAaiEtIAtBudWAgABqIS4gDUEkaiEvQQAhMEEAIQQCQANAAkACQAJAIAsgCUECdCIxaiIyQZjUgIAAaiIzKAIAIjRBf0YNACAyQejUgIAAaigCACEFDAELIARBAWohNQJAIAQgAUgNACA1IQQMBQsCQAJAAkACQAJAAkACQAJAAkACQAJAAkACQAJAAkACQAJAAkACQAJAAkAgDiAJRw0AIBQNEiAZQQAoAtiQgIAAIBdB6NwAbCACakEBdWotAAAiBUEEdiAFQQ9xIAJBAXEbIgVBACgC8I+AgAAgE2otAAAiBEEAKALsj4CAACAWQRFsai0AACICIAQgAksbIgQgBSAESxtqIApODRIgA0EIakEIaiAYQQhqKAAANgIAIAMgLykCACI2NwMYIAMgGCkAADcDCAJAIA0oAgAiN0EASg0AIDBBHmxB4JCAgABqIgVBADoAACA2QgiIpyECIDanIRQMAgtBACEEQQAoAqyQgIAAIThBACgCqJCAgAAhOQNAIANBCGogOCAaIARqLQAAIgJBDGxqIgUtAABqLQAAITogA0EIaiAFLQABai0AACEWIANBCGogBS0AAmotAAAhEyADQQhqIAUtAANqLQAAIRcgA0EIaiAFLQAEai0AACEVIANBCGogBS0ABWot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gIAAQQpBCkEAQfoBEIyAgIAAQQAoAvCPgIAAIQNBACgCmJCAgAAhBEEAKAKQkICAACEFA0AgBSACQRhsaiIALQAAIQYgAEEXai0AACEHIABBFmotAAAhCCAAQRVqLQAAIQkgAEEUai0AACEKIABBE2otAAAhCyAAQRJqLQAAIQwgAEERai0AACENIABBEGotAAAhDiAAQQ9qLQAAIQ8gAEEOai0AACEQIABBDWotAAAhESAAQQxqLQAAIRIgAEELai0AACETIABBCmotAAAhFCAAQQlqLQAAIRUgAEEIai0AACEWIABBB2otAAAhFyAAQQZqLQAAIRggAEEFai0AACEZIABBBGotAAAhGiAAQQNqLQAAIRsgAEECai0AACEcIABBAWotAAAhHUH/ASEBQQAhHgNAIAEgBCAeaiIALQAAIh8gASAfSBsiASAAQQFqLQAAIh8gASAfSBsiASAAQQJqLQAAIh8gASAfSBsiASAAQQNqLQAAIgAgASAASBshASAeQQRqIh5B0AJHDQALIAMgAmogBiAdIAYgHUgbIgAgHCAAIBxIGyIAIBsgACAbSBsiACAaIAAgGkgbIgAgGSAAIBlIGyIAIBggACAYSBsiACAXIAAgF0gbIgAgFiAAIBZIGyIAIBUgACAVSBsiACAUIAAgFEgbIgAgEyAAIBNIGyIAIBIgACASSBsiACARIAAgEUgbIgAgECAAIBBIGyIAIA8gACAPSBsiACAOIAAgDkgbIgAgDSAAIA1IGyIAIAwgACAMSBsiACALIAAgC0gbIgAgCiAAIApIGyIAIAkgACAJSBsiACAIIAAgCEgbIgAgByAAIAdIGyIAIAEgACABShs6AAAgBEHQAmohBCACQQFqIgJBgLsCRw0ACwuFCQEZfwJAIAIgAWwiCkEBSA0AIABB/wEgChCNgICAABoLQQAoApCt6YUAIQsCQCACQR9qQQV2IgwgAWwiDUEBSA0AIA1BA3EhDkEAIQ8CQCANQQRJDQAgDUH8////B3EhECANQQJ0IREgCyESQQAhDwNAIBJBADYCACASIBFqIhNBADYCACASQQRqQQA2AgAgE0EEakEANgIAIBJBCGpBADYCACATQQhqQQA2AgAgEkEMakEANgIAIBNBDGpBADYCACASQRBqIRIgECAPQQRqIg9HDQALCyAORQ0AIAsgD0ECdGohEiANQQJ0IRMDQCASQQA2AgAgEiATakEANgIAIBJBBGohEiAOQX9qIg4NAAsLIAAgCGpBADoAACALIAhBA3ZB/P///wFxaiISIBIoAgBBASAIdHI2AgACQAJAIAFBAUgNACALIA1BAnRqIRQgCUEBIAlBAUobIRUgDEEBIAxBAUsbIRYgBEEBdCEXIAZBAXQhGCANQfz///8HcSEZIA1BA3EhGiANQQJ0IRsgDUEESSEcQQAhCANAIAJFDQIgB0EBSA0BIAhBAWohCEEAIQYgAyEdQQAhHgNAIAsgHiAMbEECdGohH0EfISBBACEhA0ACQCAfICFBAnRqKAIAIhJFDQAgIUEFdCEiA0AgEkF/aiAScSEEAkAgIiASQQAgEmtxZyISa0EfaiACTg0AIAUgGCAgIBJrbGohEiAdIRMgByEOA0ACQCAAIBMvAQAiECACbGogEi8BACIPaiIRLQAAQf8BRw0AIBEgCDoAAEEBIQYgFCAMIBBsQQJ0aiAPQQN2Qfw/cWoiECAQKAIAQQEgD3RyNgIACyATQQJqIRMgEkECaiESIA5Bf2oiDg0ACwsgBCESIAQNAAsLICBBIGohICAhQQFqIiEgFkcNAAsgHSAXaiEdIB5BAWoiHiABRw0ACyAGRQ0BAkAgDUEBSA0AQQAhDgJAIBwNAEEAIQ4gCyESA0AgEiASIBtqIhMoAgA2AgAgE0EANgIAIBJBBGogE0EEaiIPKAIANgIAIA9BADYCACASQQhqIBNBCGoiDygCADYCACAPQQA2AgAgEkEMaiATQQxqIhMoAgA2AgAgE0EANgIAIBJBEGohEiAZIA5BBGoiDkcNAAsLIBpFDQAgCyAOQQJ0aiESIBohEwNAIBIgEiAbaiIOKAIANgIAIA5BADYCACASQQRqIRIgE0F/aiITDQALCyAIIBVHDQALCyAJQfkBSg0AIApBAUgNACAKQQNxIQ4gCUEBaiEPQQAhEwJAIApBBEkNACAKQXxxIRFBACETA0ACQCAAIBNqIhItAABB/wFHDQAgEiAPOgAACwJAIBJBAWoiEC0AAEH/AUcNACAQIA86AAALAkAgEkECaiIQLQAAQf8BRw0AIBAgDzoAAAsCQCASQQNqIhItAABB/wFHDQAgEiAPOgAACyARIBNBBGoiE0cNAAsLIA5FDQAgACATaiESA0ACQCASLQAAQf8BRw0AIBIgDzoAAAsgEkEBaiESIA5Bf2oiDg0ACwsLtQEBA38CQCACRQ0AIAJBB3EhA0EAIQQCQCACQQhJDQAgAkF4cSEFQQAhBANAIAAgBGoiAiABOgAAIAJBB2ogAToAACACQQZqIAE6AAAgAkEFaiABOgAAIAJBBGogAToAACACQQNqIAE6AAAgAkECaiABOgAAIAJBAWogAToAACAFIARBCGoiBEcNAAsLIANFDQAgACAEaiECA0AgAiABOgAAIAJBAWohAiADQX9qIgMNAAsLIAAL8gYBC39BACgC8I+AgAAhAEGAxX0hAUEAKALoj4CAACICIQMDQCADIAAgAWoiBEGAuwJqLQAAOgAAIANBEWogBEGBuwJqLQAAOgAAIANBImogBEGCuwJqLQAAOgAAIANBM2ogBEGDuwJqLQAAOgAAIANBxABqIQMgAUEEaiIBDQALIAJBf2ohBUEAKALMj4CAACEGQQEhBwNAIAUgB2ohASACIQRBACEIA0BBACEJAkAgBC0AACIDRQ0AAkAgAyABIAYgCGoiAC8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEECai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEEai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEGai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEIai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEKai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEMai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEOai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEQai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEESai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEUai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEWai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEYai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEaai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEcai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEeai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsCQCADIAEgAEEgai8BAEERbGotAAAiCk0NACAKIQMgCkUNAQsgAyABIABBImovAQBBEWxqLQAAIgAgAyAASRshCQsgBEEBaiAJOgAAIARBEWohBCAIQSRqIghBgMzYAEcNAAsgAkEBaiECIAdBAWoiB0ERRw0ACwu4IgERfyOAgICAAEEgayIAJICAgIAAQQAoAqyQgIAAIQFBACgC0I+AgAAiAiEDQQAhBANAIABBBDoAGCAAQYCCiBg2ABQgACAAQRRqIAQgBEH4AG4iBUH4AGxrIgZB/wFxQRhuIgdqLQAAOgAPIAdBaGwgBmohCCAEIAVBiAFsakH4AXFBGG4hCQJAIAZB3wBLDQACQEEAIAlrIgZBA3FFDQAgBkEDcSEGA0AgAEEUaiAHaiIKIApBAWotAAA6AAAgB0EBaiEHIAZBf2oiBg0ACwsgCUF/akEDSQ0AQQQhCiAAQRRqIQYDQCAGIAdqIgkgCUEBaigAADYAACAGQQRqIQYgByAKQXxqIgpHDQALCyAAIABBFGogCEEGbSIJai0AADoAECAJQXpsIAhqIQsCQCAIQRFKDQAgCSEHAkBBAyAJa0EDcSIGRQ0AIAkhBwNAIABBFGogB2oiCiAKQQFqLQAAOgAAIAdBAWohByAGQX9qIgYNAAsLIAlBA0kNAEEDIQogAEEUaiEGA0AgBiAHaiIJIAlBAWooAAA2AAAgBkEEaiEGIAcgCkF8aiIKRw0ACwsgACAAQRRqIAtBAm0iCGotAAA6ABEgCyAIQQF0ayEHAkAgC0EDSg0AIAghBgJAQQIgCGtBA3EiCkUNACAIIQYDQCAAQRRqIAZqIgkgCUEBai0AADoAACAGQQFqIQYgCkF/aiIKDQALCyAIQQFqQQNJDQBBAiEJIABBFGohCgNAIAogBmoiCCAIQQFqKAAANgAAIApBBGohCiAGIAlBfGoiCUcNAAsLIAAgAEEUaiAHai0AADoAEgJAIAdBAEoNAANAIABBFGogB2oiBiAGQQFqLQAAOgAAIAdBAEghBiAHQQFqIQcgBg0ACwsgACAALQAUOgATQbCLgIAAIQdBfyEKA0AgCkF/aiEKIAdB6ABqIQYgB0E0aiIJIQcgBigCACAFTA0ACyAFIAkoAgBrIQVB+IqAgAAhB0EAIQkDQCAJQX9qIQkgB0HoAGohBiAHQTRqIgghByAGKAIAIAVMDQALIAUgCCgCAGshBUGoi4CAACEHQQUhCANAIAhBf2ohCCAHKAIAIQYgB0E0aiILIQcgBiAFTA0ACyAFIAtBmH9qKAIAayELQfCKgIAAIQdBBSEFA0AgBUF/aiEFIAcoAgAhBiAHQTRqIgwhByAGIAtMDQALIAsgDEGYf2ooAgBrIQxBBiEGQbiKgIAAIQcDQCAGQX9qIQYgBygCACELIAdBNGohByALIAxMDQALQQUhC0EGIQcCQCAGQQVHDQBBBSEHIABBD2ogBkEFR2stAAAhCwsgACALOgAUAkACQEEBQX9BACAGQQRHGyAFQQRGGyIMQX9KDQAgB0EBaiELDAELIAchCyAAQQ9qIAxqLQAAIQcLIAAgBzoAFQJAAkBBAkEBQX9BACAGQQNHGyAFQQNGGyAIQQRGG0EDIAkbQQQgChsiDEF/Sg0AIAtBAWohBwwBCyALIQcgAEEPaiAMai0AACELCyAAIAs6ABYCQAJAQQRBA0ECQQFBf0EAIAZBAkcbIAVBAkYbIAhBA0YbIAlBf0YbIApBf0YbIgxBf0oNACAHQQFqIQsMAQsgByELIABBD2ogDGotAAAhBwsgACAHOgAXAkACQEEEQQNBAkEBQX9BACAGQQFHGyAFQQFGGyAIQQJGGyAJQX5GGyAKQX5GGyIMQX9KDQAgC0EBaiEHDAELIAshByAAQQ9qIAxqLQAAIQsLIAAgCzoAGAJAAkBBBEEDQQJBf0EAIAYbQQEgBRsgCEEBRhsgCUF9RhsgCkF9RhsiDEF/Sg0AIAdBAWohCwwBCyAHIQsgAEEPaiAMai0AACEHCyAAIAc6ABkCQAJAQQRBA0EBQX9BACAGQX9HGyAFQX9GG0ECIAgbIAlBfEYbIApBfEYbIgxBf0oNACALQQFqIQcMAQsgCyEHIABBD2ogDGotAAAhCwsgACALOgAaAkACQEEEQQNBAkEBQX9BACAGQX5HGyAFQX5GGyAIQX9GGyAJQXtGGyAKQXtGGyILQX9KDQAgB0H/AXEhCyAHQQFqIQcMAQsgAEEPaiALai0AACELCyAAIAs6ABsCQAJAQQRBA0ECQQFBf0EAIAZBfUcbIAVBfUYbIAhBfkYbIAlBekYbIApBekYbIgtBf0oNACAHQf8BcSELIAdBAWohBwwBCyAAQQ9qIAtqLQAAIQsLIAAgCzoAHAJAAkBBBEEDQQJBAUF/QQAgBkF8RxsgBUF8RhsgCEF9RhsgCUF5RhsgCkF5RhsiC0F/Sg0AIAdB/wFxIQsgB0EBaiEHDAELIABBD2ogC2otAAAhCwsgACALOgAdAkACQEEEQQNBAkEBQX9BACAGQXtHGyAFQXtGGyAIQXxGGyAJQXhGGyAKQXhGGyILQX9KDQAgB0H/AXEhCyAHQQFqIQcMAQsgAEEPaiALai0AACELCyAAIAs6AB4CQAJAQQRBA0ECQQFBf0EAIAZBekcbIAVBekYbIAhBe0YbIAlBd0YbIApBd0YbIgZBf0oNACAHQf8BcSEHDAELIABBD2ogBmotAAAhBwsgACAHOgAfQQAhBiADIQUDQCAAIABBFGogASAGaiIHLQAAai0AADoAAyAAIABBFGogB0EBai0AAGotAAA6AAQgACAAQRRqIAdBAmotAABqLQAAOgAFIAAgAEEUaiAHQQNqLQAAai0AADoABiAAIABBFGogB0EEai0AAGotAAA6AAcgACAAQRRqIAdBBWotAABqLQAAOgAIIAAgAEEUaiAHQQZqLQAAai0AADoACSAAIABBFGogB0EHai0AAGotAAA6AAogACAAQRRqIAdBCGotAABqLQAAOgALIAAgAEEUaiAHQQlqLQAAai0AADoADCAAIABBFGogB0EKai0AAGotAAA6AA0gACAAQRRqIAdBC2otAABqLQAAOgAOIAUgAEEDahCQgICAADYCACAFQQRqIQUgBkEMaiIGQdgBRw0ACyADQcgAaiEDIARBAWoiBEHA5gVHDQALQQAhCEEAKAKckICAACEJA0BB/wEhBkEAIQUDQCAGIAkgBWoiBy0AACIKIAYgCkgbIgYgB0EBai0AACIKIAYgCkgbIgYgB0ECai0AACIKIAYgCkgbIgYgB0EDai0AACIHIAYgB0gbIQYgBUEEaiIFQdACRw0ACyAIQYCx6YUAaiAGOgAAIAlB0AJqIQkgCEEBaiIIQYC7AkcNAAtBgOzrhQBB/wFBwOYFEI2AgIAAIQNBACgClJCAgAAhDUEAIQ4DQCAAQoCCiJjAoIGDBzcAFCAOQbAnbiIKQdBYbCAOaiEJIABBFGogCmotAAAhCwJAIA5Bz5MCSw0AIAohBwJAQQMgCmtBA3FFDQAgCkF/c0EDcSEGIAohBwNAIABBFGogB2oiBSAFQQFqLQAAOgAAIAdBAWohByAGQX9qIgYNAAsLIApBfGpBA0kNAEEHIQUgAEEUaiEGA0AgBiAHaiIKIApBAWooAAA2AAAgBkEEaiEGIAcgBUF8aiIFRw0ACwsgCUHQBW0iCkGwemwgCWohCCAAQRRqIApqLQAAIQwCQCAJQd8hSg0AIAohBwJAQQIgCmtBA3EiBkUNACAKIQcDQCAAQRRqIAdqIgUgBUEBai0AADoAACAHQQFqIQcgBkF/aiIGDQALCyAKQX1qQQNJDQBBBiEFIABBFGohBgNAIAYgB2oiCiAKQQFqKAAANgAAIAZBBGohBiAHIAVBfGoiBUcNAAsLIAhB+ABtIgpBiH9sIAhqIQkgAEEUaiAKai0AACEBAkAgCEHXBEoNACAKIQcCQEEBIAprQQNxIgZFDQAgCiEHA0AgAEEUaiAHaiIFIAVBAWotAAA6AAAgB0EBaiEHIAZBf2oiBg0ACwsgCkF+akEDSQ0AQQUhBSAAQRRqIQYDQCAGIAdqIgogCkEBaigAADYAACAGQQRqIQYgByAFQXxqIgVHDQALCyAJQRhtIgpBaGwgCWohCCAAQRRqIApqLQAAIQQCQCAJQd8ASg0AIAohBwJAQQAgCmtBA3EiBkUNACAKIQcDQCAAQRRqIAdqIgUgBUEBai0AADoAACAHQQFqIQcgBkF/aiIGDQALCyAKQX9qQQNJDQBBBCEFIABBFGohBgNAIAYgB2oiCiAKQQFqKAAANgAAIAZBBGohBiAHIAVBfGoiBUcNAAsLIAhBBm0iCkF6bCAIaiEJIABBFGogCmotAAAhDwJAIAhBEUoNACAKIQcCQEEDIAprQQNxIgZFDQAgCiEHA0AgAEEUaiAHaiIFIAVBAWotAAA6AAAgB0EBaiEHIAZBf2oiBg0ACwsgCkEDSQ0AQQMhBSAAQRRqIQYDQCAGIAdqIgogCkEBaigAADYAACAGQQRqIQYgByAFQXxqIgVHDQALCyAJIAlBAm0iCEEBdGshByAAQRRqIAhqLQAAIRACQCAJQQNKDQAgCCEGAkBBAiAIa0EDcSIFRQ0AIAghBgNAIABBFGogBmoiCiAKQQFqLQAAOgAAIAZBAWohBiAFQX9qIgUNAAsLIAhBAWpBA0kNAEECIQogAEEUaiEFA0AgBSAGaiIJIAlBAWooAAA2AAAgBUEEaiEFIAYgCkF8aiIKRw0ACwsgAEEUaiAHai0AACEFAkAgB0EASg0AA0AgAEEUaiAHaiIGIAZBAWotAAA6AAAgB0EASCEGIAdBAWohByAGDQALCyAAIAAtABQ6AAogACAFOgAJIAAgEDoACCAAIA86AAcgACAEOgAGIAAgAToABSAAIAw6AAQgACALOgADIA0gDkEYbGohBEEAIQggDkGAsemFAGotAABB/wFxIQsDQCAAQYCCiBg2ABQgCEEGbiIGQXpsIAhqIQogAEEUaiAGaiIHLQAAIQwCQCAIQRFLDQBBAyAIQQZua0EDcUUNACAGQX9zQQNxIQYDQCAHIAdBAWoiBS0AADoAACAFIQcgBkF/aiIGDQALCyAKIApBAm0iCUEBdGshByAAQRRqIAlqLQAAIQECQCAKQQNKDQAgCSEGAkBBAiAJa0EDcSIFRQ0AIAkhBgNAIABBFGogBmoiCiAKQQFqLQAAOgAAIAZBAWohBiAFQX9qIgUNAAsLIAlBAWpBA0kNAEECIQogAEEUaiEFA0AgBSAGaiIJIAlBAWooAAA2AAAgBUEEaiEFIAYgCkF8aiIKRw0ACwsgAEEUaiAHai0AACEFAkAgB0EASg0AA0AgAEEUaiAHaiIGIAZBAWotAAA6AAAgB0EASCEGIAdBAWohByAGDQALCyAAIAAtABRBCGo6AA4gACAFQQhqOgANIAAgAUEIajoADCAAIAxBCGo6AAsCQCAEIAhqLQAAIgcgCyAHIAtLGyIHIABBA2oQkICAgAAgA2oiBi0AAE8NACAGIAc6AAALIAhBAWoiCEEYRw0ACyAOQQFqIg5BgLsCRw0AC0HAmXohB0EAKALsj4CAACIOIQYDQCAGIAdBwNLxhQBqLQAAOgAAIAZBEWogB0HB0vGFAGotAAA6AAAgBkEiaiAHQcLS8YUAai0AADoAACAGQTNqIAdBw9LxhQBqLQAAOgAAIAZBxABqIQYgB0EEaiIHDQALIA5Bf2ohD0EBIQMDQCAPIANqIQggDiADaiEEQQAhCyACIQwDQEEAIQkCQCAEIAtBEWxqIgFBf2otAAAiB0UNAEEAIQogDCEFA0AgByAIIAUoAgBBEWxqLQAAIgYgByAGSBshCSAGRSAHIAZKcQ0BIAVBBGohBSAKQRFJIQYgCkEBaiEKIAkhByAGDQALCyABIAk6AAAgDEHIAGohDCALQQFqIgtBwOYFRw0ACyADQQFqIgNBEUcNAAsgAEEgaiSAgICAAAvjBgEJfyOAgICAAEEQayEBQQAhAkEAIQMCQCAALQAAIgRBBU8NACABIAQ6AAtBASEDCwJAIAAtAAEiBEEESw0AIAFBC2ogA2ogBDoAACADQQFqIgNBAnRBtIqAgABqKAIAIQILAkAgAC0AAiIEQQRLDQAgAUELaiADaiAEOgAAIANBAWoiA0ECdEHoioCAAGooAgAgAmohAgsCQCAALQADIgRBBEsNACABQQtqIANqIAQ6AAAgA0EBaiIDQQJ0QZyLgIAAaigCACACaiECCwJAIAAtAAQiBEEESw0AIAFBC2ogA2ogBDoAACADQQFqIgNBAnRB0IuAgABqKAIAIAJqIQILAkAgAC0ABSIEQQRLDQAgAUELaiADaiAEOgAAIANBAWoiA0ECdEGEjICAAGooAgAgAmohAgsCQCAALQAGIgRBBEsNACABQQtqIANqIAQ6AAAgA0EBaiIDQQJ0QbiMgIAAaigCACACaiECCwJAIAAtAAciBEEESw0AIAFBC2ogA2ogBDoAACADQQFqIgNBAnRB7IyAgABqKAIAIAJqIQILAkAgAC0ACCIEQQRLDQAgAUELaiADaiAEOgAAIANBAWoiA0ECdEGgjYCAAGooAgAgAmohAgsCQCAALQAJIgRBBEsNACABQQtqIANqIAQ6AAAgA0EBaiIDQQJ0QdSNgIAAaigCACACaiECCwJAIAAtAAoiBEEESw0AIAFBC2ogA2ogBDoAACADQQFqIgNBAnRBiI6AgABqKAIAIAJqIQILAkAgAC0ACyIAQQRLDQAgAUELaiADaiAAOgAAIANBAnRBwI6AgABqKAIAIAJqIQILAkBBASABLQAMIgB0IgVBf2pBASABLQALIgZ0IgdxIgNFDQADQCAAQX9qIQAgA0F/aiADcSIDDQALCwJAQQEgAS0ADSIEdCIIQX9qIAUgB3IiB3EiA0UNAANAIARBf2ohBCADQX9qIANxIgMNAAsLAkBBASABLQAOIgV0IglBf2ogCCAHciIHcSIDRQ0AA0AgBUF/aiEFIANBf2ogA3EiAw0ACwsCQCAJIAdyQX8gAS0ADyIBdEF/c3EiA0UNAANAIAFBf2ohASADQX9qIANxIgMNAAsLIAEgBSAEQQF0IABBBmwgBkEYbGpqamogAkH4AGxqC4k5ARV/I4CAgIAAQTBrIgAkgICAgABBACgC1I+AgAAhAUEAKAKokICAACECQQEhA0EAIQQDQCAAQYACOwAgIABBAjoAIiAAIABBIGogBEH//wNxQQZwIgVBAXYiBmotAAAiBzoAECAEQQZwIQggBCAEQQZuIglBBmxrIQoCQCAFQQNLDQACQEECIApBAXZrQQNxIgtFDQADQCAAQSBqIAZqIgwgDEEBai0AADoAACAGQQFqIQYgC0F/aiILDQALCyAKQQRJDQAgAEEgaiAGaiEAA0AgACAAQQFqKAAANgAAIABBBGohAAwACwsgACAAQSBqIAVBAXEiBmotAAA6ABECQCAGQQBKDQACQCAIQQZxIAhrIgVBAWpBA3FFDQAgCkECcSAJQQF0IANqakEDcSELA0AgAEEgaiAGaiIMIAxBAWotAAA6AAAgBkEBaiEGIAtBf2oiCw0ACwsgBUEDSQ0AA0AgAEEgaiAGaiILIAtBAWooAAA2AAAgBkEEaiIGQQFHDQALCyAAIAAtACA6ABJBBiEMQaiLgIAAIQYDQCAMQX9qIQwgBigCACELIAZBNGoiBSEGIAsgCUwNAAsgCSAFQZh/aigCAGshBUEHIQlB8IqAgAAhBgNAIAlBf2ohCSAGKAIAIQsgBkE0aiIKIQYgCyAFTA0ACyAFIApBmH9qKAIAayEKQQghC0G4ioCAACEGA0AgC0F/aiELIAYoAgAhBSAGQTRqIQYgBSAKTA0ACyAAIAdBAyALQQdGIgYbOgAEQQNBBCAGGyEGAkACQEEBQX9BACALQQZHGyAJQQZGGyIKQX9KDQAgBkEBaiEFDAELIAYhBSAAQRBqIApqLQAAIQYLIAAgBjoABQJAAkBBAkEBQX9BACALQQVHGyAJQQVGGyAMQQVGGyIKQX9KDQAgBUEBaiEGDAELIAUhBiAAQRBqIApqLQAAIQULIAAgBToABgJAAkBBAkEBQX9BACALQQRHGyAJQQRGGyAMQQRGGyIKQX9KDQAgBkEBaiEFDAELIAYhBSAAQRBqIApqLQAAIQYLIAAgBjoABwJAAkBBAkEBQX9BACALQQNHGyAJQQNGGyAMQQNGGyIKQX9KDQAgBUEBaiEGDAELIAUhBiAAQRBqIApqLQAAIQULIAAgBToACAJAAkBBAkEBQX9BACALQQJHGyAJQQJGGyAMQQJGGyIKQX9KDQAgBkEBaiEFDAELIAYhBSAAQRBqIApqLQAAIQYLIAAgBjoACQJAAkBBAkEBQX9BACALQQFHGyAJQQFGGyAMQQFGGyIKQX9KDQAgBUEBaiEGDAELIAUhBiAAQRBqIApqLQAAIQULIAAgBToACgJAQX9BACALG0EBIAkbQQIgDBsiC0F/TA0AIABBEGogC2otAAAhBgsgACAGOgALIAEgBEEkbGohDUEAIQwDQCAAQQRqIAIgDEEDdGoiCy0AB2otAAAhCSAAQQRqIAstAAZqLQAAIQUgAEEEaiALLQAFai0AACEKIABBBGogCy0ABGotAAAhByAAQQRqIAstAANqLQAAIQggAEEEaiALLQACai0AACEOIABBBGogCy0AAWotAAAhD0EAIQYCQCAAQQRqIAstAABqLQAAIgtBA08NACAAIAs2AhAgAEEANgIgQQEhBgsCQCAPQQJLDQAgAEEQaiAGQQJ0IgtqIA82AgAgAEEgaiALakEBNgIAIAZBAWohBgsCQCAOQQJLDQAgAEEQaiAGQQJ0IgtqIA42AgAgAEEgaiALakECNgIAIAZBAWohBgsCQCAIQQJLDQAgAEEQaiAGQQJ0IgtqIAg2AgAgAEEgaiALakEDNgIAIAZBAWohBgsCQCAHQQJLDQAgAEEQaiAGQQJ0IgtqIAc2AgAgAEEgaiALakEENgIAIAZBAWohBgsCQCAKQQJLDQAgAEEQaiAGQQJ0IgtqIAo2AgAgAEEgaiALakEFNgIAIAZBAWohBgsCQCAFQQJLDQAgAEEQaiAGQQJ0IgtqIAU2AgAgAEEgaiALakEGNgIAIAZBAWohBgsCQCAJQQJLDQAgAEEQaiAGQQJ0IgZqIAk2AgAgAEEgaiAGakEHNgIACyAAKAIoQTRsQYyKgIAAaigCACEFIAAoAiRBNGxBiIqAgABqKAIAIQogACgCIEE0bEGEioCAAGooAgAhByAALQAYIQsCQEEBIAAtABQiCXQiCEF/akEBIAAtABAiDnQiD3EiBkUNAANAIAlBf2ohCSAGQX9qIAZxIgYNAAsLAkAgCCAPckF/IAt0QX9zcSIGRQ0AA0AgC0F/aiELIAZBf2ogBnEiBg0ACwsgDSAMQQF0aiAKIAdqIAVqQQZsIA5BAXRqIAlqIAtqOwEAIAxBAWoiDEESRw0ACyADQQNqIQMgBEEBaiIEQdACRw0AC0EAKALYj4CAACEQQQAoAqyQgIAAIRFBACESA0AgAEGAAjsAICAAQQI6ACIgACAAQSBqIBIgEkH//wNxQQZuIglBBmxrIgpB//8DcSILQQF2IgZqLQAAOgAEIBJBBnAhBSASQQZuIQwCQCALQQNLDQACQEECIAVBAXZrQQNxRQ0AQQIgEiAMQQF0akEBdmtBA3EhCwNAIABBIGogBmoiDCAMQQFqLQAAOgAAIAZBAWohBiALQX9qIgsNAAsLIAVBBEkNACAAQSBqIAZqIQADQCAAIABBAWooAAA2AAAgAEEEaiEADAALCyAAIABBIGogCkEBcSIGai0AADoABQJAIAYNACAAIAAtACE6ACALIAAgAC0AIDoABkGoi4CAACEGQQohDANAIAxBf2ohDCAGKAIAIQsgBkE0aiIFIQYgCyAJTA0ACyAJIAVBmH9qKAIAayEFQfCKgIAAIQZBCyEJA0AgCUF/aiEJIAYoAgAhCyAGQTRqIgohBiALIAVMDQALIAUgCkGYf2ooAgBrIQpBDCELQbiKgIAAIQYDQCALQX9qIQsgBigCACEFIAZBNGohBiAFIApMDQALIAAgAC0ABEEDIAtBC0YiBhs6ACBBA0EEIAYbIQUCQAJAQQFBf0EAIAtBCkcbIAlBCkYbIgpBf0oNACAFQQFqIQYMAQsgBSEGIABBBGogCmotAAAhBQsgACAFOgAhAkACQEECQQFBf0EAIAtBCUcbIAlBCUYbIAxBCUYbIgpBf0oNACAGQQFqIQUMAQsgBiEFIABBBGogCmotAAAhBgsgACAGOgAiAkACQEECQQFBf0EAIAtBCEcbIAlBCEYbIAxBCEYbIgpBf0oNACAFQQFqIQYMAQsgBSEGIABBBGogCmotAAAhBQsgACAFOgAjAkACQEECQQFBf0EAIAtBB0cbIAlBB0YbIAxBB0YbIgpBf0oNACAGQQFqIQUMAQsgBiEFIABBBGogCmotAAAhBgsgACAGOgAkAkACQEECQQFBf0EAIAtBBkcbIAlBBkYbIAxBBkYbIgpBf0oNACAFQQFqIQYMAQsgBSEGIABBBGogCmotAAAhBQsgACAFOgAlAkACQEECQQFBf0EAIAtBBUcbIAlBBUYbIAxBBUYbIgpBf0oNACAGQQFqIQUMAQsgBiEFIABBBGogCmotAAAhBgsgACAGOgAmAkACQEECQQFBf0EAIAtBBEcbIAlBBEYbIAxBBEYbIgpBf0oNACAFQQFqIQYMAQsgBSEGIABBBGogCmotAAAhBQsgACAFOgAnAkACQEECQQFBf0EAIAtBA0cbIAlBA0YbIAxBA0YbIgpBf0oNACAGQQFqIQUMAQsgBiEFIABBBGogCmotAAAhBgsgACAGOgAoAkACQEECQQFBf0EAIAtBAkcbIAlBAkYbIAxBAkYbIgpBf0oNACAFQQFqIQYMAQsgBSEGIABBBGogCmotAAAhBQsgACAFOgApAkACQEECQQFBf0EAIAtBAUcbIAlBAUYbIAxBAUYbIgpBf0oNACAGQQFqIQUMAQsgBiEFIABBBGogCmotAAAhBgsgACAGOgAqAkBBf0EAIAsbQQEgCRtBAiAMGyIGQQBIDQAgAEEEaiAGai0AACEFCyAAIAU6ACsgECASQSRsaiETQQAhBQNAIABBIGogESAFQQxsaiILLQALai0AACEJIABBIGogCy0ACmotAAAhCiAAQSBqIAstAAlqLQAAIQcgAEEgaiALLQAIai0AACEIIABBIGogCy0AB2otAAAhDiAAQSBqIAstAAZqLQAAIQ8gAEEgaiALLQAFai0AACENIABBIGogCy0ABGotAAAhBCAAQSBqIAstAANqLQAAIQMgAEEgaiALLQACai0AACEBIABBIGogCy0AAWotAAAhFEEAIQYCQCAAQSBqIAstAABqLQAAIgtBA08NACAAIAs6ABBBASEGC0EAIQwCQCAUQf8BcUECSw0AIABBEGogBmogFDoAACAGQQFqIgZBAnRBtIqAgABqKAIAIQwLAkAgAUH/AXFBAksNACAAQRBqIAZqIAE6AAAgBkEBaiIGQQJ0QeiKgIAAaigCACAMaiEMCwJAIANB/wFxQQJLDQAgAEEQaiAGaiADOgAAIAZBAWoiBkECdEGci4CAAGooAgAgDGohDAsCQCAEQf8BcUECSw0AIABBEGogBmogBDoAACAGQQFqIgZBAnRB0IuAgABqKAIAIAxqIQwLAkAgDUH/AXFBAksNACAAQRBqIAZqIA06AAAgBkEBaiIGQQJ0QYSMgIAAaigCACAMaiEMCwJAIA9B/wFxQQJLDQAgAEEQaiAGaiAPOgAAIAZBAWoiBkECdEG4jICAAGooAgAgDGohDAsCQCAOQf8BcUECSw0AIABBEGogBmogDjoAACAGQQFqIgZBAnRB7IyAgABqKAIAIAxqIQwLAkAgCEH/AXFBAksNACAAQRBqIAZqIAg6AAAgBkEBaiIGQQJ0QaCNgIAAaigCACAMaiEMCwJAIAdB/wFxQQJLDQAgAEEQaiAGaiAHOgAAIAZBAWoiBkECdEHUjYCAAGooAgAgDGohDAsCQCAKQf8BcUECSw0AIABBEGogBmogCjoAACAGQQFqIgZBAnRBiI6AgABqKAIAIAxqIQwLAkAgCUH/AXFBAksNACAAQRBqIAZqIAk6AAAgBkECdEHAjoCAAGooAgAgDGohDAsCQEEBIAAtABEiC3QiCUF/akEBIAAtABAiCnQiB3EiBkUNAANAIAtBf2ohCyAGQX9qIAZxIgYNAAsLAkAgCSAHckF/IAAtABIiCXRBf3NxIgZFDQADQCAJQX9qIQkgBkF/aiAGcSIGDQALCyATIAVBAXRqIApBAXQgDEEGbGogC2ogCWo7AQAgBUEBaiIFQRJHDQALIBJBAWoiEkGoCkcNAAtBACgC0JCAgAAiFCEEQQAhAwNAIANBCCAAQQRqEJKAgIAAIAQhCUEAIQwDQCAAQQRqIAIgDGoiC0EHai0AAGotAAAhBSAAQQRqIAtBBmotAABqLQAAIQogAEEEaiALQQVqLQAAai0AACEHIABBBGogC0EEai0AAGotAAAhCCAAQQRqIAtBA2otAABqLQAAIQ4gAEEEaiALQQJqLQAAai0AACEPIABBBGogC0EBai0AAGotAAAhDUEAIQYCQCAAQQRqIAstAABqLQAAIgtBA0sNACAAIAs2AhAgAEEANgIgQQEhBgsCQCANQQNLDQAgAEEQaiAGQQJ0IgtyIA02AgAgAEEgaiALckEBNgIAIAZBAWohBgsCQCAPQQNLDQAgAEEQaiAGQQJ0IgtyIA82AgAgAEEgaiALckECNgIAIAZBAWohBgsCQCAOQQNLDQAgAEEQaiAGQQJ0IgtqIA42AgAgAEEgaiALakEDNgIAIAZBAWohBgsCQCAIQQNLDQAgAEEQaiAGQQJ0IgtqIAg2AgAgAEEgaiALakEENgIAIAZBAWohBgsCQCAHQQNLDQAgAEEQaiAGQQJ0IgtqIAc2AgAgAEEgaiALakEFNgIAIAZBAWohBgsCQCAKQQNLDQAgAEEQaiAGQQJ0IgtqIAo2AgAgAEEgaiALakEGNgIAIAZBAWohBgsCQCAFQQNLDQAgAEEQaiAGQQJ0IgZqIAU2AgAgAEEgaiAGakEHNgIACyAJIAAoAiRBNGxBiIqAgABqKAIAIAAoAiBBNGxBhIqAgABqKAIAaiAAKAIoQTRsQYyKgIAAaigCAGogACgCLEE0bEGQioCAAGooAgBqQRhsIAAoAhwiBiAAKAIYIgtIciAGIAAoAhQiBUggCyAFSGogCyAAKAIQIgpIIAUgCkhqIAYgCkhqQQNsakEBdGo7AQAgCUECaiEJIAxBCGoiDEGQAUcNAAsgBEEkaiEEIANBAWoiA0GQDUcNAAtBACgC1JCAgAAiEyESQQAhEANAIBBBDCAAQQRqEJKAgIAAIBIhCUEAIQwDQCAAQQRqIBEgDGoiC0ELai0AAGotAAAhBSAAQQRqIAtBCmotAABqLQAAIQogAEEEaiALQQlqLQAAai0AACEHIABBBGogC0EIai0AAGotAAAhCCAAQQRqIAtBB2otAABqLQAAIQ4gAEEEaiALQQZqLQAAai0AACEPIABBBGogC0EFai0AAGotAAAhAiAAQQRqIAtBBGotAABqLQAAIQ0gAEEEaiALQQNqLQAAai0AACEEIABBBGogC0ECai0AAGotAAAhAyAAQQRqIAtBAWotAABqLQAAIQFBACEGAkAgAEEEaiALLQAAai0AACILQQNLDQAgACALNgIQIABBADYCIEEBIQYLAkAgAUEDSw0AIABBEGogBkECdCILciABNgIAIABBIGogC3JBATYCACAGQQFqIQYLAkAgA0EDSw0AIABBEGogBkECdCILciADNgIAIABBIGogC3JBAjYCACAGQQFqIQYLAkAgBEEDSw0AIABBEGogBkECdCILaiAENgIAIABBIGogC2pBAzYCACAGQQFqIQYLAkAgDUEDSw0AIABBEGogBkECdCILaiANNgIAIABBIGogC2pBBDYCACAGQQFqIQYLAkAgAkEDSw0AIABBEGogBkECdCILaiACNgIAIABBIGogC2pBBTYCACAGQQFqIQYLAkAgD0EDSw0AIABBEGogBkECdCILaiAPNgIAIABBIGogC2pBBjYCACAGQQFqIQYLAkAgDkEDSw0AIABBEGogBkECdCILaiAONgIAIABBIGogC2pBBzYCACAGQQFqIQYLAkAgCEEDSw0AIABBEGogBkECdCILaiAINgIAIABBIGogC2pBCDYCACAGQQFqIQYLAkAgB0EDSw0AIABBEGogBkECdCILaiAHNgIAIABBIGogC2pBCTYCACAGQQFqIQYLAkAgCkEDSw0AIABBEGogBkECdCILaiAKNgIAIABBIGogC2pBCjYCACAGQQFqIQYLAkAgBUEDSw0AIABBEGogBkECdCIGaiAFNgIAIABBIGogBmpBCzYCAAsgCSAAKAIkQTRsQYiKgIAAaigCACAAKAIgQTRsQYSKgIAAaigCAGogACgCKEE0bEGMioCAAGooAgBqIAAoAixBNGxBkIqAgABqKAIAakEYbCAAKAIcIgYgACgCGCILSHIgBiAAKAIUIgVIIAsgBUhqIAsgACgCECIKSCAFIApIaiAGIApIakEDbGpBAXRqOwEAIAlBAmohCSAMQQxqIgxB2AFHDQALIBJBJGohEiAQQQFqIhBB6NwARw0AC0EAIQYDQCAGQcDS8YUAaiAULwEAOwEAIAZBwtLxhQBqIBRBAmovAQA7AQAgBkHE0vGFAGogFEEEai8BADsBACAGQcbS8YUAaiAUQRJqLwEAOwEAIAZByNLxhQBqIBRBFGovAQA7AQAgBkHK0vGFAGogFEEWai8BADsBACAGQczS8YUAaiAUQQhqLwEAOwEAIAZBztLxhQBqIBRBDmovAQA7AQAgBkHQ0vGFAGogFEEaai8BADsBACAGQdLS8YUAaiAUQSBqLwEAOwEAIBRBJGohFCAGQRRqIgZBwIYCRw0AC0EAIQYDQCAGQYDZ84UAaiATLwEAOwEAIAZBgtnzhQBqIBNBAmovAQA7AQAgBkGE2fOFAGogE0EEai8BADsBACAGQYbZ84UAaiATQRJqLwEAOwEAIAZBiNnzhQBqIBNBFGovAQA7AQAgBkGK2fOFAGogE0EWai8BADsBACAGQYzZ84UAaiATQQhqLwEAOwEAIAZBjtnzhQBqIBNBDmovAQA7AQAgBkGQ2fOFAGogE0Eaai8BADsBACAGQZLZ84UAaiATQSBqLwEAOwEAIBNBJGohEyAGQRRqIgZBoMAORw0AC0EAKAKQremFAEGApOgDaiIMQZANQejcAEHA0vGFAEEKQYDZ84UAQQpBCkEAQfoBEIyAgIAAQQAoAtSQgIAAIQZBsMZ+IQsDQCALQfDSg4YAaiAGLwEAOwEAIAtBwIyFhgBqIAZBAmovAQA7AQAgC0GQxoaGAGogBkEEai8BADsBACALQeD/h4YAaiAGQQZqLwEAOwEAIAtBsLmJhgBqIAZBCGovAQA7AQAgC0GA84qGAGogBkEKai8BADsBACALQdCsjIYAaiAGQQxqLwEAOwEAIAtBoOaNhgBqIAZBDmovAQA7AQAgC0Hwn4+GAGogBkEQai8BADsBACALQcDZkIYAaiAGQRJqLwEAOwEAIAtBkJOShgBqIAZBFGovAQA7AQAgC0HgzJOGAGogBkEWai8BADsBACALQbCGlYYAaiAGQRhqLwEAOwEAIAtBgMCWhgBqIAZBGmovAQA7AQAgC0HQ+ZeGAGogBkEcai8BADsBACALQaCzmYYAaiAGQR5qLwEAOwEAIAtB8OyahgBqIAZBIGovAQA7AQAgC0HAppyGAGogBkEiai8BADsBACAGQSRqIQYgC0ECaiILDQALQQAhBkEAKAKQremFACIHQYCqhBNqIQ1BACgC2JCAgAAhE0EAIQQDQCAHIAZqIAwgBmotAAAiC0EPIAtBD0kbIgk6AAACQCALRQ0AIA0gBEECdGogBjYCACAEQQFqIQQLAkACQCAGQQFxRQ0AIBMgBkEBdmoiCyALLQAAIAlBBHRyOgAADAELIBMgBkEBdmogCToAAAsgBkEBaiIGQYCVwglHDQALIBNBwIrhBGohEiAHQYCVwglqIQZBACgC0JCAgAAhAUEAIRRBASERA0AgBiEOIBIgFEHAiuEEbGpBAEHAiuEEEI2AgIAAGkEAIQICQCAEQQFIDQAgEyARQcCK4QRsaiEDQQAhD0EAIQIDQCANIA9BAnRqKAIAIghBAXQgCEHo3ABtIgZB0LkBbGtBoJmChgBqIQkgASAGQSRsaiEMIAcgCGotAAAhBkEAIQUCQANAIAYgByAMLwEAQejcAGwgCS8BAGpqLQAAIgsgBiALSBshCiALRSAGIAtKcQ0BIAxBAmohDCAJQdC5AWohCSAFQRFJIQsgBUEBaiEFIAohBiALDQALCyAOIAhqIAo6AAACQCAKQQFIDQAgDSACQQJ0aiAINgIAIAJBAWohAgsgAyAIQQF1aiIGIAYtAAAgCiAIQQJ0QQRxdHI6AAAgD0EBaiIPIARHDQALC0EAIQYDQAJAIAcgBmoiCy0AAA0AIA4gBmpBADoAAAsCQCALQQFqLQAADQAgDiAGakEBakEAOgAACwJAIAtBAmotAAANACAOIAZqQQJqQQA6AAALIAZBA2oiBkGAlcIJRw0ACyARQQFqIREgAiEEIAchBiAOIQcgFEEBaiIUQQpHDQALIABBMGokgICAgAAL5wcBDH8jgICAgABBEGsiAySAgICAACACQQJqIQQgAEEYbSEFQfiKgIAAIQYDQCAEQQFqIQQgBkHoAGohByAGQTRqIgghBiAHKAIAIAVMDQALIAJBAWohByAFIAgoAgBrIQlBqIuAgAAhBgNAIAdBAWohByAGKAIAIQggBkE0aiIKIQYgCCAJTA0ACyAJIApBmH9qKAIAayEKQfCKgIAAIQYgAiEIA0AgCEEBaiEIIAYoAgAhCSAGQTRqIgshBiAJIApMDQALIAJBf2ohCSAKIAtBmH9qKAIAayELQbiKgIAAIQYDQCAJQQFqIQkgBigCACEKIAZBNGohBiAKIAtMDQALIANBACkDuI+AgAA3AwggA0EAKQOwj4CAADcDACAAIAVBGGxrIgrAIgZBBm8hDCADIAZBBm0iC8AiBkECdGooAgAhDQJAIApBEUoNAAJAQQMgBmtBA3EiCkUNACAGIApqIQAgAyAGQQJ0aiEGA0AgBiAGQQRqIgUoAgA2AgAgBSEGIApBf2oiCg0ACyAAIQYLIAtB/wFxQQNJDQAgBkF9aiEKIAMgBkECdGohBgNAIAYgBkEEaikCADcCACAGQQhqIAZBDGopAgA3AgAgBkEQaiEGIApBBGoiCg0ACwsgDCAMQQJtIgBBAXRrIQsgAyAAQQJ0aigCACEOAkAgDEEDSg0AIAAhDAJAQQIgAGtBA3EiCkUNACAAIApqIQwgAyAAQQJ0aiEGA0AgBiAGQQRqIgUoAgA2AgAgBSEGIApBf2oiCg0ACwsgAEEBakEDSQ0AIAxBfmohCiADIAxBAnRqIQYDQCAGIAZBBGopAgA3AgAgBkEIaiAGQQxqKQIANwIAIAZBEGohBiAKQQRqIgoNAAsLIAMgC0ECdGoiCigCACEGAkAgC0EASg0AIAogAyALQQFqIgVBAnRqKAIANgIAIAtFDQAgAyAFQQJ0aiADIAtBAmpBAnRqIgooAgA2AgAgBUUNACAKIAtBAnQgA2pBDGooAgA2AgALIAMoAgAhCgJAIAFBAEwNACACQf8BIAEQjYCAgAAaCyAJIA06AAAgCCAOOgAAIAcgBjoAACAEIAo6AAACQCABQQFIDQAgAUEBcSEJAkACQCABQQFHDQBBBCEHQQAhBgwBCyABQf7///8HcSEIQQQhB0EAIQYDQAJAIAIgBmoiBC0AAEH/AUcNACAEIAc6AAAgB0EBaiEHCwJAIARBAWoiBC0AAEH/AUcNACAEIAc6AAAgB0EBaiEHCyAIIAZBAmoiBkcNAAsLIAlFDQAgAiAGaiIGLQAAQf8BRw0AIAYgBzoAAAsgA0EQaiSAgICAAAvHBgEdf0EAKAL8j4CAACEAAkACQEEAKAKAkICAACIBLwEAIgINAEF/IQMMAQsgAC8BAEELdCEEQQAoAoyQgIAAIQVBACgCiJCAgAAhBkEAKAKEkICAACEHQX8hAwNAIAQgBiACQQAgAmtxZyIIQf89c0EBdCIJai8BACAHQR8gCGtBAXRqLwEAc2pB7wNsIAUgCWovAQBqIgggAyAIIANJGyEDIAJBf2ogAnEiAg0ACwtBACgCkK3phQAhCiADQQFqIQlBACgC9I+AgAAiCyADQbHz3QFsQf///wdxIgNBAnRqIQICQAJAAkADQCACKAIAIghFDQEgCCAJRg0CIAsgA0EBakH///8HcSIDQQJ0aiECDAALCyACIAk2AgBBACgC+I+AgAAiDCADakEAOgAADAELQQAoAviPgIAAIQwLIApB7gM2AgBBACgCjJCAgAAhB0EAKAKIkICAACENQQAoAoSQgIAAIQ5BACgCyI+AgAAhD0EAKALEj4CAACEQQQAoAsCPgIAAIRFBASESQQAhE0EBIRQDQAJAIBMgEiIVTg0AA0AgDyAKIBNBAnRqKAIAIgIgAkHvA24iAkHvA2xrQSRsaiEWIBAgAkH/D3FBJGxqIRcgESACQQt2QSRsaiEYQQAhGQNAIBYgGUEBdCICai8BACEaIBcgAmovAQAhGwJAAkAgASAYIAJqLwEAIhxBAXQiA2ovAQAiAg0AQX8hAwwBCyAaQQR0IQQgACADai8BAEELdCEFIA4gG0EFdGohBkF/IQMDQCAFIA1BHyACQQAgAmtxZ2siCCAEakEBdCIJai8BACAGIAhBAXRqLwEAc2pB7wNsIAcgCWovAQBqIgggAyAIIANJGyEDIAJBf2ogAnEiAg0ACwsgA0EBaiEJIAsgA0Gx890BbEH///8HcSIDQQJ0aiECAkACQANAIAIoAgAiCEUNASAIIAlGDQIgCyADQQFqQf///wdxIgNBAnRqIQIMAAsLIAIgCTYCACAMIANqIBQ6AAAgCiASQQJ0aiAcQQt0IBtqQe8DbCAaajYCACASQQFqIRILIBlBAWoiGUESRw0ACyATQQFqIhMgFUcNAAsLIBUhEyAUQQFqIhRBCUcNAAsL4gQDD38Dfgp/QQAhAEEAKAKkkICAAEH/AUGAgIAEEI2AgIAAIQFBACgCoJCAgAAiAkEANgLc8QkgAUEAOgC3vAJBACgCyJCAgAAiA0EAOgC3vAJBACgCzJCAgAAiBEEAOgC3vAJBACgCkK3phQAiBUKAgICAgO74BDcDAEEAKALEkICAACIGQbe8AjYC3PEJQQAoAriQgIAAIQdBACgCtJCAgAAhCEEAKAKwkICAACEJQQEhCkEBIQtBACEMA0ACQCAAIAtODQAgDEEBaiENIAshDgNAIAcgBSAAQQN0aikDACIPQv//////AYMiECAQQhiAIhFCGH59p0EKbGohEiAJIBBCgIg7gKdBFGxqIRMgCCARp0GAuwJwQRRsaiEUIA9CJIinIRVBACEWA0ACQAJAIAEgEyAWQQF0IhdqMwEAQoC7An4gFCAXajMBAHxCGH4gEiAWajEAAHwiD0IgiCIQpyIYQbe8AmxBt7wCaiAPpyIZQbHz3QFsc0H///8DcSIXaiIaLQAAIhtB/wFGDQADQAJAIAIgF0ECdGooAgAgGUcNACAQIBtB8AFxQQR2rVENAwsgASAXQQFqQf///wNxIhdqIhotAAAiG0H/AUcNAAsLIAIgF0ECdCIbaiAZNgIAIBogGEEEdCANajoAACAGIBtqIBU2AgAgAyAXaiAWOgAAIAQgF2ogDToAACAFIA5BA3RqIBetQiSGIA+ENwMAIApBAWohCiAOQQFqIQ4LIBZBAWoiFkEKRw0ACyAAQQFqIgAgC0cNAAsgCyEAIA4hCwsgDEEBaiIMQQhHDQALIAoL+gIAQQAgATYCxKachgBBACAANgLAppyGAEEAIAI2AsimnIYAQQAgAzYCzKachgBBACAENgLQppyGAEEAKAKskICAACECQah+IQEDQCABIAIgAWoiAEHYAWotAABqQbionIYAakEAOgAAIAEgAEHZAWotAABqQbionIYAakEBOgAAIAEgAEHaAWotAABqQbionIYAakECOgAAIAEgAEHbAWotAABqQbionIYAakEDOgAAIAEgAEHcAWotAABqQbionIYAakEEOgAAIAEgAEHdAWotAABqQbionIYAakEFOgAAIAEgAEHeAWotAABqQbionIYAakEGOgAAIAEgAEHfAWotAABqQbionIYAakEHOgAAIAEgAEHgAWotAABqQbionIYAakEIOgAAIAEgAEHhAWotAABqQbionIYAakEJOgAAIAEgAEHiAWotAABqQbionIYAakEKOgAAIAEgAEHjAWotAABqQbionIYAakELOgAAIAFBDGoiAQ0ACwuuBAEMfyOAgICAAEEQayIAJICAgIAAQQAoAsymnIYAIQFBACgCqJCAgAAhAkHAqJyGACEDQQAhBANAIAAgBEEDbiIFQQNwIgY6AAkgACAEIAVBA2xrIgU6AAggACAEQQluQQNwIgc6AAogACAEQRtuQQNwIgg6AAsgACAEQdEAbkEDcCIJOgAMIAAgBEHzAW5BA3AiCjoADSAAIARB2QVuQQNwIgs6AA4gACALIAogCSAIIAcgBiAFampqampqQf8BcUEDcCIFQQNzQQAgBRs6AA8gAyEIQQAhBwNAIAggASAHaiIFQQZqLQAAIABBCGogAiAHaiIGQQZqLQAAai0AAGpBA3BB2QVsIAVBBWotAAAgAEEIaiAGQQVqLQAAai0AAGpBA3BB8wFsIAVBBGotAAAgAEEIaiAGQQRqLQAAai0AAGpBA3BB0QBsIAVBA2otAAAgAEEIaiAGQQNqLQAAai0AAGpBA3BBG2wgBUECai0AACAAQQhqIAZBAmotAABqLQAAakEDcEEJbCAFQQFqLQAAIABBCGogBkEBai0AAGotAABqQQNwQQNsIAUtAAAgAEEIaiAGLQAAai0AAGpBA3Bqampqamo7AQAgCEECaiEIIAdBCGoiB0GQAUcNAAsgA0EkaiEDIARBAWoiBEGLEUcNAAtBACgCwKachgBBgLsCQYsRQQAoAsyPgIAAQRJBwKichgBBEkESQQBBChCMgICAACAAQRBqJICAgIAAC6khAwx/A34YfyOAgICAAEGADWsiASSAgICAAEEAKAKskICAACECQah+IQMDQCABQaALaiADIAIgA2oiBEHYAWotAABqakHYAWpBADoAACABQaALaiADIARB2QFqLQAAampB2AFqQQE6AAAgAUGgC2ogAyAEQdoBai0AAGpqQdgBakECOgAAIAFBoAtqIAMgBEHbAWotAABqakHYAWpBAzoAACABQaALaiADIARB3AFqLQAAampB2AFqQQQ6AAAgAUGgC2ogAyAEQd0Bai0AAGpqQdgBakEFOgAAIAFBoAtqIAMgBEHeAWotAABqakHYAWpBBjoAACABQaALaiADIARB3wFqLQAAampB2AFqQQc6AAAgAUGgC2ogAyAEQeABai0AAGpqQdgBakEIOgAAIAFBoAtqIAMgBEHhAWotAABqakHYAWpBCToAACABQaALaiADIARB4gFqLQAAampB2AFqQQo6AAAgAUGgC2ogAyAEQeMBai0AAGpqQdgBakELOgAAIANBDGoiAw0ACyABQaALakEBciEFIAFBoAtqQQJyIQYgAUGgC2pBA3IhByABQaALakEEciEIIAFBoAtqQQVyIQlBACgC0KachgAhCkHQj6GGACELQdDbjJ0AIQxBACkD8ImAgAAhDUEAKQPoiYCAACEOQQApA+CJgIAAIQ9BACEQA0AgCSEDQQUhBANAIAMiEUEBaiEDIAQiEkEBaiIEQTRsQZiKgIAAaigCACAQTA0ACyAQIBJBNGxBmIqAgABqKAIAayETQQQhAyAIIQQDQCAEIhRBAWohBCADIhVBAWoiA0E0bEGUioCAAGooAgAgE0wNAAsgEyAVQTRsQZSKgIAAaigCAGshE0EDIQMgByEEA0AgBCIWQQFqIQQgAyIXQQFqIgNBNGxBkIqAgABqKAIAIBNMDQALIBMgF0E0bEGQioCAAGooAgBrIRNBAiEDIAYhBANAIAQiGEEBaiEEIAMiGUEBaiIDQTRsQYyKgIAAaigCACATTA0ACyATIBlBNGxBjIqAgABqKAIAayETQQEhAyAFIQQDQCAEIhpBAWohBCADIhtBAWoiA0E0bEGIioCAAGooAgAgE0wNAAsgEyAbQTRsQYiKgIAAaigCAGshE0EAIQMDQCADIgRBAWoiA0E0bEGEioCAAGooAgAgE0wNAAsgAUGgC2ogA2ohHEHQfCEdIAFB0ApqIR5BqH4hAwNAIBwgA2pB1wFqLQAAIR8gGi0AACEgIBgtAAAhISAWLQAAISIgFC0AACETIAEgES0AADYCNCABIBM2AjAgASAiNgIsIAEgITYCKCABICA2AiQgASAfNgIgIAFChICAgNAANwMQIAFCgoCAgDA3AwggAUKAgICAEDcDAEEBISICQCAfICBNDQBBACEiIAFBADYCBCABIB82AiQLQQIhHyABQSBqICJBAnQiInIgIDYCACABICJyQQE2AgACQCABKAIkIiAgIUwNACABICA2AiggASABKAIENgIIQQEhHyABKAIgIiAgIUwNACABICA2AiQgASABKAIANgIEQQAhHwsgAUEgaiAfQQJ0IiByICE2AgAgASAgckECNgIAIAEoAgwhHwJAAkAgASgCKCIgIAEoAiwiIUoNAEEDISAMAQsgASAgNgIsIAEgASgCCDYCDEECISAgASgCJCIiICFMDQAgASAiNgIoIAEgASgCBDYCCEEBISAgASgCICIiICFMDQAgASAiNgIkIAEgASgCADYCBEEAISALIAFBIGogIEECdCIgciAhNgIAIAEgIHIgHzYCAEEEISACQCABKAIsIiEgE0wNACABICE2AjAgASABKAIMNgIQQQMhICABKAIoIiEgE0wNACABICE2AiwgASABKAIINgIMQQIhICABKAIkIiEgE0wNACABICE2AiggASABKAIENgIIQQEhICABKAIgIiEgE0wNACABICE2AiQgASABKAIANgIEQQAhIAsgAUGgB2ogHWpBsANqISEgAUEgaiAgQQJ0IiBqIBM2AgAgASAgakEENgIAIAEoAhQhHwJAAkAgASgCMCIgIAEoAjQiE0oNAEEFISAMAQsgASAgNgI0IAEgASgCEDYCFEEEISAgASgCLCIiIBNMDQAgASAiNgIwIAEgASgCDDYCEEEDISAgASgCKCIiIBNMDQAgASAiNgIsIAEgASgCCDYCDEECISAgASgCJCIiIBNMDQAgASAiNgIoIAEgASgCBDYCCEEBISAgASgCICIiIBNMDQAgASAiNgIkIAEgASgCADYCBEEAISALIAEgIEECdCIgaiAfNgIAIAFBIGogIGogEzYCACAhIAEpAwA3AwAgIUEIaiABKQMINwMAICFBEGogAUEQaiIiKQMANwMAIB4gASgCNCIjQTRsQZiKgIAAaigCACABKAIwIiRBNGxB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AQAAAAIAAAADAAAABAAAAAUAAAAAAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAIAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAADAAAAAwAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAABAAAAAYAAAAEAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAUAAAAKAAAACgAAAAUAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAGAAAADwAAABQAAAAPAAAABgAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABAAAABwAAABUAAAAjAAAAIwAAABUAAAAHAAAAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAgAAAAcAAAAOAAAAEYAAAA4AAAAHAAAAAgAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAAJAAAAJAAAAFQAAAB+AAAAfgAAAFQAAAAkAAAACQAAAAEAAAAAAAAAAAAAAAAAAAABAAAACgAAAC0AAAB4AAAA0gAAAPwAAADSAAAAeAAAAC0AAAAKAAAAAQAAAAAAAAAAAAAAAQAAAAsAAAA3AAAApQAAAEoBAADOAQAAzgEAAEoBAAClAAAANwAAAAsAAAABAAAAAAAAAAEAAAAMAAAAQgAAANwAAADvAQAAGAMAAJwDAAAYAwAA7wEAANwAAABCAAAADAAAAAEAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAIAAAADAAAAANADBG5hbWUAEA9zZWFyY2gtdjExLndhc20BlgMgAAtpbml0X3RhYmxlcwEIbGVhZl9wdHICCmxlYWZfY291bnQDCHNsb3RfcHRyBA1jcmVhdGVfc2VhcmNoBQhzZXRfYmVzdAYLc3RlcF9zZWFyY2gHDHBhcnRpYWxSYW5rMwgJaGVhcF9iYXNlCQpzbG90X3N0YXRzCgtzZXRfc2NyYXRjaAsLYnVpbGRfcHJ1bmUMB2Jmc1BhaXINBm1lbXNldA4SYnVpbGRfY29ybmVyX3JlYWNoDwhidWlsZF9lNRAHZTVPZkVwQxELYnVpbGRfam9pbnQSDnBhcnRpYWxEZWNvZGU0EwtidWlsZF9leGFjdBQIYnVpbGRfcDIVCGluaXRfcGRiFhBidWlsZF9jb3JuZXJfcGRiFxBidWlsZF9lZGdlX3RyYW5zGA5idWlsZF9lZGdlX2JmcxkLaWRhX3NvbF9wdHIaCWlkYV9zdGF0cxsKY3JlYXRlX2lkYRwMZWRnZVNldEJvdW5kHQxzZXRfaWRhX2Jlc3QeCHN0ZXBfaWRhHw1pZGFDaGlsZEZyYW1lBxIBAA9fX3N0YWNrX3BvaW50ZXIJCgEABy5yb2RhdGEAOAlwcm9kdWNlcnMBDHByb2Nlc3NlZC1ieQEMVWJ1bnR1IGNsYW5nETE4LjEuMyAoMXVidW50dTEpACwPdGFyZ2V0X2ZlYXR1cmVzAisPbXV0YWJsZS1nbG9iYWxzKwhzaWduLWV4dA==";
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
    const pC4 = alloc(Uint16Array, 1680 * 18), pE4w = alloc(Uint16Array, 11880 * 18);
    const pJ44 = alloc(Uint8Array, 11 * 9979200), pH44 = alloc(Uint8Array, 19958400);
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
    const pScratch = alloc(Uint32Array, 32000000);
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
      pCp2, pUd, pSp, pE3, pC3m, pp2Par, pp2Mov, pp2Dis, pC4, pE4w, pJ44, pH44);
    wasm.set_scratch(pScratch, 32000000);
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
      partialRank3(cube.cp), e3wOfEp(cube.ep), partialRank4(cube.cp), partialRank4(cube.ep), h1(tw, fl, sl), wasmScratch, wasmScratch + 64, v.holder.bestLen);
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
  const mlb = st ? st.minLeafBound : 999;
  return [-(t.r.best.length), mlb, t.L1];
}
function rankVariants(r, refL) {
  return [...r.variants].sort((a, b) => {
    const sa = a.ls && a.ls[refL], sb = b.ls && b.ls[refL];
    const ma = sa ? sa.minLeafBound : 999, mb = sb ? sb.minLeafBound : 999;
    if (ma !== mb) return ma - mb;
    const ga = sa ? sa.goodLeaves : 0, gb = sb ? sb.goodLeaves : 0;
    if (ga !== gb) return gb - ga;
    if (a.minLeafBound !== b.minLeafBound) return a.minLeafBound - b.minLeafBound;
    return (sa ? sa.spent : 0) - (sb ? sb.spent : 0);
  });
}
function probeExtend(level, cubeFilter, pool, probeCap, steps, refL, maxRank) {
  // steps: [[cap, signalFn], ...] cumulative caps with the signal that
  // earns the extension to that cap (checked on the refreshed state).
  for (let rank = 0; rank < maxRank && pool > 0; rank++) {
    const cubes = [...results.values()]
      .filter((r) => r.best.length > 0 && cubeFilter(r))
      .sort((a, b) => cubePriority(b) - cubePriority(a));
    for (const r of cubes) {
      if (pool <= 0) break;
      if (!cubeFilter(r)) continue;
      const v = rankVariants(r, refL)[rank];
      if (!v) continue;
      if (level < Math.max(9, h1Start(v))) continue;
      if (v.ls && v.ls[level] && v.ls[level].done) continue;
      pool -= stepVariant(r, v, level, Math.min(probeCap, pool));
      for (const [cap, sig] of steps) {
        const st = v.ls[level];
        if (pool <= 0 || !st || st.done) break;
        if (!sig(st, v, r)) break;
        pool -= stepVariant(r, v, level, Math.min(cap - st.spent, pool));
      }
    }
  }
  return pool;
}
function extendSignalled(level, cubeFilter, pool, cap, sig) {
  const tasks = [];
  for (const r of results.values()) {
    if (r.best.length === 0 || !cubeFilter(r)) continue;
    for (const v of r.variants) {
      const st = v.ls && v.ls[level];
      if (st && !st.done && sig(st, v, r)) tasks.push({ r, v, st });
    }
  }
  tasks.sort((a, b) => ((a.st.minLeafBound - a.r.best.length) - (b.st.minLeafBound - b.r.best.length)) || (b.st.goodLeaves - a.st.goodLeaves) || (cubePriority(b.r) - cubePriority(a.r)));
  for (const t of tasks) {
    if (pool <= 0) break;
    if (!cubeFilter(t.r)) continue;
    pool -= stepVariant(t.r, t.v, level, Math.min(cap - t.st.spent, pool));
  }
  return pool;
}
function probeGlobal(level, cubeFilter, pool, probeCap, refL) {
  const tasks = [];
  for (const r of results.values()) {
    if (r.best.length === 0 || !cubeFilter(r)) continue;
    for (const v of r.variants) {
      if (level < Math.max(9, h1Start(v))) continue;
      if (v.ls && v.ls[level] && v.ls[level].done) continue;
      const st = v.ls && v.ls[refL];
      const key = (st ? st.minLeafBound : 999) - r.best.length;
      tasks.push({ r, v, key });
    }
  }
  tasks.sort((a, b) => (a.key - b.key) || (cubePriority(b.r) - cubePriority(a.r)));
  for (const t of tasks) {
    if (pool <= 0) break;
    if (!cubeFilter(t.r)) continue;
    pool -= stepVariant(t.r, t.v, level, Math.min(probeCap, pool));
  }
  return pool;
}
function runExploit(tasks, pool, slice) {
  let progress = true;
  let pass = 0;
  while (pool > 0 && progress) {
    progress = false;
    const passSlice = slice;
    tasks.sort((a, b) => {
      const ka = taskKey(a), kb = taskKey(b);
      return (ka[0] - kb[0]) || (ka[1] - kb[1]) || (ka[2] - kb[2]);
    });
    for (const t of tasks) {
      if (pool <= 0) break;
      const { r, v, L1 } = t;
      if (L1 > r.best.length) continue;
      if (v.ls && v.ls[L1] && v.ls[L1].done) continue;
      const spent = stepVariant(r, v, L1, Math.min(passSlice, pool));
      if (spent > 0) { pool -= spent; progress = true; }
    }
    pass++;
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
let poolLeft = POOL_B;
for (const r of results.values()) {
  if (gapOf(r) < 1 || poolLeft <= 0) continue;
  for (const v of r.variants) {
    if (poolLeft <= 0) break;
    if (v.ls && v.ls[12] && v.ls[12].done) continue;
    poolLeft -= stepVariant(r, v, 12, Math.min(800000, poolLeft));
  }
}
poolLeft -= 4000000 - probeExtend(13, (r) => r.best.length >= 16 && gapOf(r) >= 1, Math.min(poolLeft, 4000000), 150000, [], 12, 6);
poolLeft = extendSignalled(13, (r) => r.best.length >= 16 && gapOf(r) >= 1, poolLeft, 700000, (st, v, r) => st.minLeafBound <= r.best.length - 1 || st.goodLeaves >= 1);
poolLeft = extendSignalled(13, (r) => r.best.length >= 16 && gapOf(r) >= 1, poolLeft, 2500000, (st) => st.minLeafBound <= 17 || st.goodLeaves >= 1);
poolLeft = runExploit(allTasks([13, 14], (r) => r.best.length >= 17 && gapOf(r) >= 1, 3), POOL_C + poolLeft, 2000000);
poolLeft = runExploit(allTasks([14, 15], (r) => r.best.length >= 18 && gapOf(r) >= 1, 2), POOL_D + poolLeft, 2000000);
const l15Total = POOL_L15P + poolLeft;
const l15Left = probeGlobal(15, (r) => r.best.length >= 19, Math.min(l15Total, 1800000), 800000, 14);
poolLeft = extendSignalled(15, (r) => r.best.length >= 19, l15Total - 1800000 + l15Left, 6000000, (st) => st.minLeafBound <= 16 || st.goodLeaves >= 1);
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

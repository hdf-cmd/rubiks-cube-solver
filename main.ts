// Rubik's Cube solver: Kociemba two-phase algorithm, implemented from scratch.
// Phase 1 drives the cube into the G1 subgroup (orientations fixed, slice edges
// in the slice) with IDA* over twist/flip/slice coordinates. Phase 2 finishes
// inside G1 over corner/UD-edge/slice-edge permutation coordinates, guided by
// pair pruning tables and a depth-8 pattern database of exact phase-2
// distances. Phase-1 solutions are streamed by increasing length and each is
// paired with a phase-2 search bounded by the best total so far, with
// same-face merging at the junction; interior phase-1 nodes are also pruned
// by phase-2-aware bounds (cornerReach). Six variants are tried: all
// three choices of phase-1 axis by whole-cube rotation conjugation, each on
// the cube and on its inverse. Later passes deepen phase 1 to lengths 13-14
// on the hardest cubes from shared node pools. All tables are generated at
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

function permRank(p) {
  const n = p.length;
  let r = 0;
  for (let i = 0; i < n; i++) { let cnt = 0; for (let j = i + 1; j < n; j++) if (p[j] < p[i]) cnt++; r += cnt * FACT[n - 1 - i]; }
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
const pruneTwistSlice = new Uint8Array(2187 * 495).fill(255);
const pruneFlipSlice = new Uint8Array(2048 * 495).fill(255);
const pruneTwistFlip = new Uint8Array(2187 * 2048).fill(255);
const pruneCornerSlice = new Uint8Array(40320 * 24).fill(255);
const pruneUdEdgeSlice = new Uint8Array(40320 * 24).fill(255);
const pruneCornerEdge3 = new Uint8Array(40320 * 336).fill(255);
const pruneUdEdgeCorner3 = new Uint8Array(40320 * 336).fill(255);
const edge3Move = new Uint16Array(336 * 10);
const corner3Move = new Uint16Array(336 * 10);
// cornerMin[cp]: phase-2 distance lower bound from the corner permutation
// alone (minimised over slice permutations); used as a cheap leaf filter.
const cornerMin = new Uint8Array(40320);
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
  table[startA * sizeB + startB] = 0;
  // Pre-scale moveA by sizeB so the inner loop is one add per neighbour.
  const scaledA = new Uint32Array(moveA.length);
  for (let i = 0; i < moveA.length; i++) scaledA[i] = moveA[i] * sizeB;
  let frontier = new Uint32Array(1024);
  frontier[0] = startA * sizeB + startB;
  let fLen = 1;
  let d = 0;
  while (fLen > 0) {
    let next = new Uint32Array(Math.max(1024, fLen * 4));
    let nLen = 0;
    const nd = d + 1;
    for (let fi = 0; fi < fLen; fi++) {
      const idx = frontier[fi];
      const a = (idx / sizeB) | 0;
      const b = idx - a * sizeB;
      const aBase = a * strideA, bBase = b * strideB;
      for (let mi = 0; mi < moveCount; mi++) {
        const nIdx = scaledA[aBase + mi] + moveB[bBase + mi];
        if (table[nIdx] === 255) {
          table[nIdx] = nd;
          if (nLen === next.length) {
            const grown = new Uint32Array(next.length * 2); grown.set(next); next = grown;
          }
          next[nLen++] = nIdx;
        }
      }
    }
    frontier = next; fLen = nLen;
    d = nd;
  }
}
const cornerMove2 = new Uint16Array(40320 * 10); // cornerMove restricted to phase-2 moves
function buildPruningTables() {
  for (let cIdx = 0; cIdx < 40320; cIdx++) for (let mi = 0; mi < 10; mi++) cornerMove2[cIdx * 10 + mi] = cornerMove[cIdx * 18 + PHASE2_MOVES[mi]];
  bfsPair(pruneTwistSlice, 2187, 495, twistMove, 18, sliceMove, 18, 18, 0, SLICE_GOAL);
  bfsPair(pruneFlipSlice, 2048, 495, flipMove, 18, sliceMove, 18, 18, 0, SLICE_GOAL);
  bfsPair(pruneTwistFlip, 2187, 2048, twistMove, 18, flipMove, 18, 18, 0, 0);
  bfsPair(pruneCornerSlice, 40320, 24, cornerMove2, 10, slicePermMove, 10, 10, 0, 0);
  for (let cp = 0; cp < 40320; cp++) {
    let mn = 255;
    for (let sp = 0; sp < 24; sp++) { const v = pruneCornerSlice[cp * 24 + sp]; if (v < mn) mn = v; }
    cornerMin[cp] = mn;
  }
  bfsPair(pruneUdEdgeSlice, 40320, 24, udEdgeMove, 10, slicePermMove, 10, 10, 0, 0);
  buildPartialMoves();
  bfsPair(pruneCornerEdge3, 40320, 336, cornerMove2, 10, edge3Move, 10, 10, 0, 0);
  bfsPair(pruneUdEdgeCorner3, 40320, 336, udEdgeMove, 10, corner3Move, 10, 10, 0, 0);
}

// ---- phase-2-aware phase-1 pruning tables ----
// cornerReach[cp*17+r]: min cornerMin over corner perms reachable from cp
// in at most r moves (any of the 18). Lower-bounds the phase-2 distance of
// any G1 leaf reachable within r more phase-1 moves.
const cornerReach = new Uint8Array(40320 * 17);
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
const p2Keys = new Float64Array(P2_CAP).fill(-1);
const p2Parent = new Float64Array(P2_CAP);
const p2Move = new Uint8Array(P2_CAP);
const p2Dist = new Uint8Array(P2_CAP);
let p2Count = 0;

function p2Hash(key) {
  let h = Math.imul(key % 4294967296, 2654435761);
  h ^= Math.imul(Math.floor(key / 4294967296) + 1, 40503);
  return (h >>> 0) & P2_MASK;
}
function p2Find(key) {
  let i = p2Hash(key);
  while (true) {
    const k = p2Keys[i];
    if (k === key) return i;
    if (k === -1) return -1;
    i = (i + 1) & P2_MASK;
  }
}
function p2Insert(key, parent, move, dist) {
  let i = p2Hash(key);
  while (p2Keys[i] !== -1) {
    if (p2Keys[i] === key) return false;
    i = (i + 1) & P2_MASK;
  }
  p2Keys[i] = key; p2Parent[i] = parent; p2Move[i] = move; p2Dist[i] = dist;
  p2Count++;
  return true;
}
function buildPhase2Table() {
  p2Insert(0, -1, 0, 0);
  let frontier = [0];
  for (let d = 0; d < P2_DEPTH; d++) {
    const next = [];
    for (const key of frontier) {
      const sp = key % 24;
      const tmp = Math.floor(key / 24);
      const ep = tmp % 40320;
      const cp = Math.floor(tmp / 40320);
      for (let mi = 0; mi < 10; mi++) {
        const nkey = (cornerMove2[cp * 10 + mi] * 40320 + udEdgeMove[ep * 10 + mi]) * 24 + slicePermMove[sp * 10 + mi];
        if (p2Insert(nkey, key, mi, d + 1)) next.push(nkey);
      }
    }
    frontier = next;
  }
}
function invMove(m) { return faceOf(m) * 3 + [2, 1, 0][m % 3]; }
function p2Path(key) {
  const moves = [];
  let k = key;
  while (k !== 0) {
    const i = p2Find(k);
    moves.push(invMove(PHASE2_MOVES[p2Move[i]]));
    k = p2Parent[i];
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
const POOL13 = 36000000;
const POOL14 = 1000000;
const POOL15 = 500000;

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

  const orderBuf = [], twBuf = [], flBuf = [], slBuf = [], hBuf = [], cpBuf = [], srtBuf = [];
  for (let d = 0; d <= 18; d++) {
    orderBuf.push(new Int8Array(18));
    twBuf.push(new Int16Array(18)); flBuf.push(new Int16Array(18));
    slBuf.push(new Int16Array(18)); hBuf.push(new Int8Array(18));
    cpBuf.push(new Uint16Array(18)); srtBuf.push(new Int8Array(18));
  }
  const cntHv = new Int8Array(20), posHv = new Int8Array(20);
  let levelStartNodes = 0;

  // Streaming phase-1 DFS for one exact length: every G1 leaf that passes
  // a cheap corner-permutation filter is paired with phase 2 immediately,
  // so improvements tighten the bounds for the rest of the level. Interior
  // nodes are pruned by phase-2-aware bounds (cornerReach). Moves are
  // ordered by child phase-1 heuristic.
  function searchDfs(tw, fl, sl, cp, depth, limit, prevFace, hv) {
    if (stop) return;
    if (++nodes > nodeBudget) { stop = true; return; }
    if (depth === limit) {
      if (hv === 0 && limit + cornerMin[cp] - 1 < bestLen) {
        const [h, p1, lcp, lep, lsp, le3, lc3] = leafCoords();
        if (limit + h - 1 < lastMinLeafBound) lastMinLeafBound = limit + h - 1;
        if (limit + h - 1 < bestLen) tryPhase2(p1, lcp, lep, lsp, le3, lc3);
      }
      return;
    }
    if (hv > limit - depth) return;
    const rem0 = limit - depth;
    if (limit + cornerReach[cp * 17 + (rem0 < 16 ? rem0 : 16)] - 1 >= bestLen) return;
    const ob = orderBuf[depth], tb = twBuf[depth], fb = flBuf[depth], sb = slBuf[depth], hb = hBuf[depth], cb = cpBuf[depth], srt = srtBuf[depth];
    const rem = limit - depth - 1;
    let cnt = 0;
    const twB = tw * 18, flB = fl * 18, slB = sl * 18, cpB = cp * 18;
    const allow = ALLOWED[prevFace + 1];
    const allowLen = ALLOWED_LEN[prevFace + 1];
    for (let ai = 0; ai < allowLen; ai++) {
      const m = allow[ai];
      const ntw = twistMove[twB + m], nfl = flipMove[flB + m], nsl = sliceMove[slB + m];
      const ts = pruneTwistSlice[ntw * 495 + nsl];
      if (ts > rem) continue;
      const fs = pruneFlipSlice[nfl * 495 + nsl];
      if (fs > rem) continue;
      const tf = pruneTwistFlip[ntw * 2048 + nfl];
      if (tf > rem) continue;
      const ch = ts > fs ? (ts > tf ? ts : tf) : (fs > tf ? fs : tf);
      ob[cnt] = m; tb[cnt] = ntw; fb[cnt] = nfl; sb[cnt] = nsl; hb[cnt] = ch; cb[cnt] = cornerMove[cpB + m];
      cnt++;
    }
    for (let i = 0; i < cnt; i++) srt[i] = i;
    for (let i = 1; i < cnt; i++) {
      const key = srt[i], kv = hb[key];
      let j = i - 1;
      while (j >= 0 && hb[srt[j]] > kv) { srt[j + 1] = srt[j]; j--; }
      srt[j + 1] = key;
    }
    for (let i = 0; i < cnt; i++) {
      const ci = srt[i];
      path.push(ob[ci]);
      searchDfs(tb[ci], fb[ci], sb[ci], cb[ci], depth + 1, limit, FACE_OF[ob[ci]], hb[ci]);
      path.pop();
      if (stop || nodes - levelStartNodes > levelCap) return;
    }
  }

  const cp0 = cornerPermOf(cube);
  for (let L1 = Math.max(startL1, minPhase1); L1 <= maxPhase1 && L1 < bestLen && !stop; L1++) {
    levelStartNodes = nodes;
    searchDfs(tw, fl, sl, cp0, 0, L1, -1, startL1);
  }
  return best;
}

// Resumable exact-length phase-1 search: an explicit-stack DFS whose state
// persists between steps, so a truncated level can be continued later
// without re-exploring nodes. Used by the deep passes to screen variants
// cheaply and then spend the pool only where leaf bounds look promising.
function createLevelSearch(cube, best, L1) {
  const obA = [], tbA = [], fbA = [], sbA = [], hbA = [], cbA = [], srtA = [];
  for (let d = 0; d <= L1; d++) {
    obA.push(new Int8Array(18)); tbA.push(new Int16Array(18)); fbA.push(new Int16Array(18));
    sbA.push(new Int16Array(18)); hbA.push(new Int8Array(18)); cbA.push(new Uint16Array(18)); srtA.push(new Int8Array(18));
  }
  const st = {
    cube, L1, depth: 0, path: [], done: false,
    best, bestLen: best.length, capLen: Infinity, minLeafBound: 999,
    fTw: new Int32Array(20), fFl: new Int32Array(20), fSl: new Int32Array(20),
    fCp: new Int32Array(20), fHv: new Int32Array(20), fPf: new Int32Array(20),
    fCnt: new Int32Array(20), fNext: new Int32Array(20),
    obA, tbA, fbA, sbA, hbA, cbA, srtA,
  };
  st.fTw[0] = twistOf(cube); st.fFl[0] = flipOf(cube); st.fSl[0] = sliceOf(cube);
  st.fCp[0] = cornerPermOf(cube); st.fHv[0] = h1(st.fTw[0], st.fFl[0], st.fSl[0]); st.fPf[0] = -1;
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
  const fTw = st.fTw, fFl = st.fFl, fSl = st.fSl, fCp = st.fCp, fHv = st.fHv, fPf = st.fPf, fCnt = st.fCnt, fNext = st.fNext;
  const obA = st.obA, tbA = st.tbA, fbA = st.fbA, sbA = st.sbA, hbA = st.hbA, cbA = st.cbA, srtA = st.srtA;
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
  }
  let depth = st.depth;
  let bestLen = Math.min(st.bestLen, st.capLen);
  path.length = L1;
  let cTw = fTw[depth], cFl = fFl[depth], cSl = fSl[depth], cCp = fCp[depth], cHv = fHv[depth], cPf = fPf[depth];
  while (true) {
    if (nodes > nodeBudget) break;
    if (fCnt[depth] === -1) {
      // Enter node.
      if (++nodes > nodeBudget) break;
      if (depth === L1) {
        if (cHv === 0 && L1 + cornerMin[cCp] - 1 < bestLen) {
          const [h, p1, lcp, lep, lsp, le3, lc3] = leafCoords();
          if (L1 + h - 1 < st.minLeafBound) st.minLeafBound = L1 + h - 1;
          if (L1 + h - 1 < bestLen) {
            tryPhase2(p1, lcp, lep, lsp, le3, lc3);
            bestLen = Math.min(st.bestLen, st.capLen);
            if (st.bestLen < st.capLen) { st.depth = depth; return nodes; }
          }
        }
        fCnt[depth] = 0; fNext[depth] = 0;
      } else if (cHv > L1 - depth) {
        fCnt[depth] = 0; fNext[depth] = 0;
      } else if (L1 + cornerReach[cCp * 17 + Math.min(L1 - depth, 16)] - 1 >= bestLen) {
        fCnt[depth] = 0; fNext[depth] = 0;
      } else {
        const rem = L1 - depth - 1;
        const twB = cTw * 18, flB = cFl * 18, slB = cSl * 18, cpB = cCp * 18;
        const ob = obA[depth], tb = tbA[depth], fb = fbA[depth], sb = sbA[depth], hb = hbA[depth], cb = cbA[depth], srt = srtA[depth];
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
          const tf = pruneTwistFlip[ntw * 2048 + nfl];
          if (tf > rem) continue;
          const ch = ts > fs ? (ts > tf ? ts : tf) : (fs > tf ? fs : tf);
          ob[cnt] = m; tb[cnt] = ntw; fb[cnt] = nfl; sb[cnt] = nsl; hb[cnt] = ch; cb[cnt] = cornerMove[cpB + m];
          cnt++;
        }
        for (let i = 0; i < cnt; i++) srt[i] = i;
        for (let i = 1; i < cnt; i++) {
          const key = srt[i], kv = hb[key];
          let j = i - 1;
          while (j >= 0 && hb[srt[j]] > kv) { srt[j + 1] = srt[j]; j--; }
          srt[j + 1] = key;
        }
        fCnt[depth] = cnt; fNext[depth] = 0;
      }
      if (fCnt[depth] === 0) {
        // Backtrack.
        if (depth === 0) { st.done = true; break; }
        depth--;
        cTw = fTw[depth]; cFl = fFl[depth]; cSl = fSl[depth]; cCp = fCp[depth]; cHv = fHv[depth]; cPf = fPf[depth];
        continue;
      }
    }
    if (fNext[depth] < fCnt[depth]) {
      const ci = srtA[depth][fNext[depth]++];
      cTw = tbA[depth][ci]; cFl = fbA[depth][ci]; cSl = sbA[depth][ci]; cCp = cbA[depth][ci];
      cHv = hbA[depth][ci]; cPf = FACE_OF[obA[depth][ci]];
      fTw[depth + 1] = cTw; fFl[depth + 1] = cFl; fSl[depth + 1] = cSl; fCp[depth + 1] = cCp;
      fHv[depth + 1] = cHv; fPf[depth + 1] = cPf; fCnt[depth + 1] = -1; fNext[depth + 1] = 0;
      path[depth] = obA[depth][ci];
      depth++;
    } else {
      if (depth === 0) { st.done = true; break; }
      depth--;
      cTw = fTw[depth]; cFl = fFl[depth]; cSl = fSl[depth]; cCp = fCp[depth]; cHv = fHv[depth]; cPf = fPf[depth];
    }
  }
  st.depth = depth;
  return nodes;
}

function moveName(m) { return FACES[faceOf(m)] + ['', '2', "'"][m % 3]; }

// ---------------------------------------------------------------- main
buildMoveTables();
buildPruningTables();
buildPhase2Table();
buildCornerReach();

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
// Pass 1: phase-1 lengths up to 12 on every variant. Variants with the
// shortest basic solutions run first so the length cap tightens early and
// later variants prune harder.
for (const r of results.values()) {
  if (r.best.length === 0) continue;
  const ordered = r.variants.slice().sort((a, b) => a.sol.length - b.sol.length);
  for (const v of ordered) {
    const { mapped } = runVariant(r.cube, v, r.best.length, 12, 320000, 450000);
    if (mapped && mapped.length < r.best.length) r.best = mapped;
  }
}
// Deep passes: phase-1 lengths 13, 14, 15 in turn, using resumable level
// searches. Each pass first screens every variant of the hardest cubes with
// a small allowance, then continues only the variants whose leaf bounds
// look promising, round-robin, until the pool is spent.
function stepVariant(r, v, L1, allowance) {
  if (!v.ls) v.ls = {};
  let st = v.ls[L1];
  if (!st) { st = createLevelSearch(v.vcube, v.sol, L1); v.ls[L1] = st; }
  if (st.done) return 0;
  const beforeLen = st.bestLen;
  const spent = levelSearchStep(st, allowance, r.best.length);
  v.sol = st.best;
  if (st.minLeafBound < v.minLeafBound) v.minLeafBound = st.minLeafBound;
  if (st.bestLen < beforeLen) {
    const mapped = mapBackVariant(r.cube, v);
    if (mapped && mapped.length < r.best.length) r.best = mapped;
  }
  return spent;
}
const AXIS_RANK = [1, 2, 0]; // tie-break order: axis 2, then 0, then 1
function deepPass(L1, poolTotal, minBest, stageCaps) {
  let pool = poolTotal;
  const cubeBound = (r) => Math.min(...r.variants.map((v) => (v.ls && v.ls[L1 - 1] ? v.ls[L1 - 1].minLeafBound : v.minLeafBound)));
  const cubes = [...results.values()].filter((r) => r.best.length >= minBest).sort((a, b) => (b.best.length - a.best.length) || (cubeBound(a) - cubeBound(b)));
  for (const r of cubes) {
    if (pool <= 0) break;
    if (r.best.length < minBest) continue;
    const ordered = r.variants.slice().sort((a, b) => {
      const ka = (a.ls && a.ls[L1 - 1] ? a.ls[L1 - 1].minLeafBound : a.minLeafBound);
      const kb = (b.ls && b.ls[L1 - 1] ? b.ls[L1 - 1].minLeafBound : b.minLeafBound);
      return (a.sol.length - b.sol.length) || (AXIS_RANK[a.axis] - AXIS_RANK[b.axis]) || (a.inv - b.inv) || (ka - kb);
    });
    const cum = new Map();
    let improved = false;
    for (const cap of stageCaps) {
      if (improved || pool <= 0) break;
      for (const v of ordered) {
        if (pool <= 0) break;
        const used = cum.get(v) ?? 0;
        if (used >= cap) continue;
        const st = v.ls && v.ls[L1];
        if (st && st.done) continue;
        const before = r.best.length;
        const spent = stepVariant(r, v, L1, Math.min(pool, cap - used));
        pool -= spent;
        cum.set(v, used + spent);
        if (r.best.length < before) { improved = true; break; }
      }
    }
  }
}
deepPass(13, POOL13, 18, [2500000, 9000000]);
deepPass(14, POOL14, 19, [4000000]);
deepPass(15, POOL15, 19, [5000000]);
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

// Nonogram solver: exact line DP (automaton forward/backward) + belief propagation
// decimation search with sound probing, activity-guided branching, and a small
// portfolio of deterministic configurations. Work-budgeted (no clock), so two
// executions write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2, CAP = 1e15;
const clampLO = (x: number) => x < -30 ? -30 : x > 30 ? 30 : x;

function buildLine(clue: number[]) {
  const k = clue.length, off: number[] = [];
  let n = 0;
  for (let j = 0; j < k; j++) { off.push(n); n += clue[j] + 1; }
  const T = n; n += 1;
  const nextF = new Int32Array(n).fill(-1), nextE = new Int32Array(n).fill(-1);
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    nextE[off[j]] = off[j];
    nextF[off[j]] = off[j] + 1;
    for (let r = 1; r < b; r++) nextF[off[j] + r] = off[j] + r + 1;
    nextE[off[j] + b] = j + 1 < k ? off[j + 1] : T;
  }
  nextE[T] = T;
  const start = k > 0 ? off[0] : T;
  const accept = k > 0 ? [T, off[k - 1] + clue[k - 1]] : [T];
  // combined reverse transitions: predecessors of t with edge mask (1 = via F, 2 = via E)
  const revOff = new Int32Array(n + 1);
  for (let s = 0; s < n; s++) {
    if (nextF[s] >= 0) revOff[nextF[s] + 1]++;
    if (nextE[s] >= 0 && nextE[s] !== nextF[s]) revOff[nextE[s] + 1]++;
  }
  for (let i = 0; i < n; i++) revOff[i + 1] += revOff[i];
  const revList = new Int32Array(revOff[n]), revMask = new Uint8Array(revOff[n]);
  const cur = revOff.slice();
  for (let s = 0; s < n; s++) {
    if (nextF[s] >= 0) { const t = nextF[s]; revList[cur[t]] = s; revMask[cur[t]] = nextE[s] === t ? 3 : 1; cur[t]++; }
    if (nextE[s] >= 0 && nextE[s] !== nextF[s]) { const t = nextE[s]; revList[cur[t]] = s; revMask[cur[t]] = 2; cur[t]++; }
  }
  return { clue, n, start, nextF, nextE, accept, revOff, revList, revMask };
}
type Line = ReturnType<typeof buildLine>;

interface LineCache {
  cells: Int8Array; fwd: Float64Array; bwd: Float64Array; act: Int32Array; actCnt: Int32Array;
  bStamp: Int32Array; bGenPos: Int32Array; bAct: Int32Array; bActCnt: Int32Array;
  out: Int8Array; marg: Float64Array; total: number; valid: boolean; bwdValid: boolean; fwdDeath: number;
}

interface P {
  damping: number; thrLO: number; batchCap: number; bpIters0: number; bpIters: number;
  probeUnk: number; probeTrials: number; tightUnk?: number; jitter?: number; bpBranch?: boolean;
  hint?: Int8Array;
}

class Solver {
  W: number; H: number; rows: Line[]; cols: Line[];
  work = 0; budget = Infinity; rngState = 1; bumpInc = 1; stampGen = 0; bGen = 0;
  maxL: number; maxS: number;
  fwd: Float64Array; bwd: Float64Array; lineBuf: Int8Array; outBuf: Int8Array;
  wBuf: Float64Array; loBuf: Float64Array;
  actList: Int32Array; actCnt: Int32Array; actStamp: Int32Array; bStamp: Int32Array;
  bActA: Int32Array; bActB: Int32Array;
  rowCount: Float64Array; colCount: Float64Array;
  rowMarg: Float64Array[]; colMarg: Float64Array[];
  rowCache: LineCache[]; colCache: LineCache[];
  bpRowLO: Float64Array; bpColLO: Float64Array; beliefLO: Float64Array;
  activity: Float64Array; impact: Float64Array;
  fixF: Float64Array; fixE: Float64Array;
  nodesSinceRestart = 0; restartInterval = 120;
  lastContra: number[] | null = null;
  probeMovedAny = false; jitter = 0;

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][]) {
    this.W = W; this.H = H;
    this.rows = rowClues.map(buildLine);
    this.cols = colClues.map(buildLine);
    this.maxL = Math.max(W, H);
    this.maxS = Math.max(2, ...this.rows.map(r => r.n), ...this.cols.map(c => c.n));
    const S = this.maxS, L = this.maxL;
    this.fwd = new Float64Array((L + 1) * S);
    this.bwd = new Float64Array((L + 1) * S);
    this.lineBuf = new Int8Array(L);
    this.outBuf = new Int8Array(L);
    this.wBuf = new Float64Array(L);
    this.loBuf = new Float64Array(L);
    this.actList = new Int32Array((L + 1) * S);
    this.actCnt = new Int32Array(L + 1);
    this.actStamp = new Int32Array(S);
    this.bStamp = new Int32Array((L + 1) * S);
    this.bActA = new Int32Array(S);
    this.bActB = new Int32Array(S);
    this.rowCount = new Float64Array(H);
    this.colCount = new Float64Array(W);
    this.rowMarg = rowClues.map(() => new Float64Array(W));
    this.colMarg = colClues.map(() => new Float64Array(H));
    const mkCache = (len: number): LineCache => ({
      cells: new Int8Array(len), fwd: new Float64Array((len + 1) * S), bwd: new Float64Array((len + 1) * S),
      act: new Int32Array((len + 1) * S), actCnt: new Int32Array(len + 1),
      bStamp: new Int32Array((len + 1) * S), bGenPos: new Int32Array(len + 1),
      bAct: new Int32Array((len + 1) * S), bActCnt: new Int32Array(len + 1),
      out: new Int8Array(len), marg: new Float64Array(len),
      total: 0, valid: false, bwdValid: false, fwdDeath: -1,
    });
    this.rowCache = rowClues.map(() => mkCache(W));
    this.colCache = colClues.map(() => mkCache(H));
    this.bpRowLO = new Float64Array(W * H);
    this.bpColLO = new Float64Array(W * H);
    this.beliefLO = new Float64Array(W * H);
    this.activity = new Float64Array(W * H);
    this.impact = new Float64Array(W * H);
    this.fixF = new Float64Array(W * H).fill(-1);
    this.fixE = new Float64Array(W * H).fill(-1);
  }

  rng() {
    let a = this.rngState = (this.rngState + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  // Exact line solve with per-line incremental cache: only the span between the first and last
  // changed cell is recomputed (forward from first diff, backward from last diff).
  solveLine(ln: Line, L: number, marg: Float64Array, cache: LineCache) {
    const { start, nextF, nextE, revOff, revList, revMask } = ln;
    const S = this.maxS, line = this.lineBuf, out = this.outBuf;
    const stamp = this.actStamp;
    const fwd = cache.fwd, bwd = cache.bwd, act = cache.act, actCnt = cache.actCnt;
    const bStamp = cache.bStamp, bGenPos = cache.bGenPos, bAct = cache.bAct, bActCnt = cache.bActCnt;
    let p = 0, q = L - 1;
    if (cache.valid) {
      p = -1; q = -1;
      for (let i = 0; i < L; i++) if (line[i] !== cache.cells[i]) { if (p < 0) p = i; q = i; }
      if (p < 0) {
        for (let i = 0; i < L; i++) { out[i] = cache.out[i]; marg[i] = cache.marg[i]; }
        return cache.total;
      }
      if (cache.fwdDeath >= 0 && p > cache.fwdDeath) return 0;
    }
    if (p === 0) { fwd[start] = 1; act[0] = start; actCnt[0] = 1; }
    for (let i = p; i < L; i++) {
      const v = line[i], base = i * S, nb = (i + 1) * S;
      const gen = ++this.stampGen;
      let nc = 0;
      const cnt = actCnt[i];
      if (v === U) {
        for (let ai = 0; ai < cnt; ai++) {
          const s = act[base + ai], c = fwd[base + s];
          const tf = nextF[s]; if (tf >= 0) { if (stamp[tf] !== gen) { stamp[tf] = gen; act[nb + nc++] = tf; fwd[nb + tf] = c; } else { const x = fwd[nb + tf] + c; fwd[nb + tf] = x > CAP ? CAP : x; } }
          const te = nextE[s]; if (te >= 0) { if (stamp[te] !== gen) { stamp[te] = gen; act[nb + nc++] = te; fwd[nb + te] = c; } else { const x = fwd[nb + te] + c; fwd[nb + te] = x > CAP ? CAP : x; } }
        }
      } else if (v === F) {
        for (let ai = 0; ai < cnt; ai++) {
          const s = act[base + ai], c = fwd[base + s];
          const tf = nextF[s]; if (tf >= 0) { if (stamp[tf] !== gen) { stamp[tf] = gen; act[nb + nc++] = tf; fwd[nb + tf] = c; } else { const x = fwd[nb + tf] + c; fwd[nb + tf] = x > CAP ? CAP : x; } }
        }
      } else {
        for (let ai = 0; ai < cnt; ai++) {
          const s = act[base + ai], c = fwd[base + s];
          const te = nextE[s]; if (te >= 0) { if (stamp[te] !== gen) { stamp[te] = gen; act[nb + nc++] = te; fwd[nb + te] = c; } else { const x = fwd[nb + te] + c; fwd[nb + te] = x > CAP ? CAP : x; } }
        }
      }
      actCnt[i + 1] = nc;
      if (nc === 0) {
        for (let j = 0; j < L; j++) cache.cells[j] = line[j];
        cache.valid = true; cache.fwdDeath = i; cache.bwdValid = false; cache.total = 0;
        return 0;
      }
    }
    let total = 0;
    const acc = ln.accept;
    for (let ai = 0; ai < actCnt[L]; ai++) { const s = act[L * S + ai]; if (s === acc[0] || s === acc[1]) total += fwd[L * S + s]; }
    if (total === 0) {
      for (let j = 0; j < L; j++) cache.cells[j] = line[j];
      cache.valid = true; cache.fwdDeath = -1; cache.bwdValid = false; cache.total = 0;
      return 0;
    }
    let bFrom: number;
    if (cache.bwdValid && cache.valid) bFrom = q;
    else {
      const gL = ++this.bGen;
      bGenPos[L] = gL;
      let bc = 0;
      for (const a of acc) { bwd[L * S + a] = 1; bStamp[L * S + a] = gL; bAct[L * S + bc++] = a; }
      bActCnt[L] = bc;
      bFrom = L - 1;
    }
    for (let i = bFrom; i >= 0; i--) {
      const v = line[i], base = i * S, nb = (i + 1) * S;
      const gen = ++this.stampGen;
      const gI = ++this.bGen;
      bGenPos[i] = gI;
      const gNext = bGenPos[i + 1];
      let bc = 0;
      const needMask = v === F ? 1 : v === E ? 2 : 3;
      const bnCnt = bActCnt[i + 1];
      for (let bi = 0; bi < bnCnt; bi++) {
        const t = bAct[nb + bi];
        for (let ri = revOff[t]; ri < revOff[t + 1]; ri++) {
          if (!(revMask[ri] & needMask)) continue;
          const s = revList[ri];
          if (stamp[s] === gen) continue;
          stamp[s] = gen;
          let c = 0;
          if (v !== E) { const tf = nextF[s]; if (tf >= 0 && bStamp[nb + tf] === gNext) c += bwd[nb + tf]; }
          if (v !== F) { const te = nextE[s]; if (te >= 0 && bStamp[nb + te] === gNext) c += bwd[nb + te]; }
          bwd[base + s] = c > CAP ? CAP : c;
          bStamp[base + s] = gI;
          if (c > 0) bAct[base + bc++] = s;
        }
      }
      bActCnt[i] = bc;
    }
    for (let i = 0; i < L; i++) {
      const v = line[i];
      if (v !== U) { out[i] = v; marg[i] = v === F ? total : 0; continue; }
      const base = i * S, nb = (i + 1) * S;
      const gNext = bGenPos[i + 1];
      let cf = 0, ce = 0;
      const cnt = actCnt[i];
      for (let ai = 0; ai < cnt; ai++) {
        const s = act[base + ai], c = fwd[base + s];
        const tf = nextF[s]; if (tf >= 0 && bStamp[nb + tf] === gNext) cf += c * bwd[nb + tf];
        const te = nextE[s]; if (te >= 0 && bStamp[nb + te] === gNext) ce += c * bwd[nb + te];
      }
      marg[i] = cf > CAP ? CAP : cf;
      out[i] = cf === 0 ? E : ce === 0 ? F : U;
    }
    for (let j = 0; j < L; j++) { cache.cells[j] = line[j]; cache.out[j] = out[j]; cache.marg[j] = marg[j]; }
    cache.valid = true; cache.fwdDeath = -1; cache.bwdValid = true; cache.total = total;
    return total;
  }

  propagate(grid: Int8Array, dirtyR: Uint8Array, dirtyC: Uint8Array): string {
    const { W, H } = this;
    for (;;) {
      let progressed = false;
      for (let y = 0; y < H; y++) {
        if (!dirtyR[y]) continue;
        dirtyR[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) { const v = grid[y * W + x]; this.lineBuf[x] = v; if (v === U) unk++; }
        if (unk === 0) { this.rowCount[y] = 1; continue; }
        if (++this.work > this.budget) return 'budget';
        const total = this.solveLine(this.rows[y], W, this.rowMarg[y], this.rowCache[y]);
        if (total === 0) { this.lastContra = [0, y]; return 'contradiction'; }
        this.rowCount[y] = total;
        for (let x = 0; x < W; x++) if (this.outBuf[x] !== this.lineBuf[x]) { grid[y * W + x] = this.outBuf[x]; dirtyC[x] = 1; progressed = true; }
      }
      for (let x = 0; x < W; x++) {
        if (!dirtyC[x]) continue;
        dirtyC[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) { const v = grid[y * W + x]; this.lineBuf[y] = v; if (v === U) unk++; }
        if (unk === 0) { this.colCount[x] = 1; continue; }
        if (++this.work > this.budget) return 'budget';
        const total = this.solveLine(this.cols[x], H, this.colMarg[x], this.colCache[x]);
        if (total === 0) { this.lastContra = [1, x]; return 'contradiction'; }
        this.colCount[x] = total;
        for (let y = 0; y < H; y++) if (this.outBuf[y] !== this.lineBuf[y]) { grid[y * W + x] = this.outBuf[y]; dirtyR[y] = 1; progressed = true; }
      }
      if (!progressed) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array) {
    const { W, H } = this;
    const clueOf = (get: (i: number) => number, L: number) => { const o: number[] = []; let r = 0; for (let i = 0; i < L; i++) { if (get(i) === F) r++; else if (r) { o.push(r); r = 0; } } if (r) o.push(r); return o; };
    const same = (a: number[], b: number[]) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) if (!same(clueOf(i => grid[y * W + i], W), this.rows[y].clue)) return false;
    for (let x = 0; x < W; x++) if (!same(clueOf(i => grid[i * W + x], H), this.cols[x].clue)) return false;
    return true;
  }

  allDirty(): [Uint8Array, Uint8Array] { return [new Uint8Array(this.H).fill(1), new Uint8Array(this.W).fill(1)]; }
  dirtyFor(cells: number[]): [Uint8Array, Uint8Array] {
    const dr = new Uint8Array(this.H), dc = new Uint8Array(this.W);
    for (const c of cells) { dr[(c / this.W) | 0] = 1; dc[c % this.W] = 1; }
    return [dr, dc];
  }
  countUnk(grid: Int8Array) { let n = 0; for (let i = 0; i < grid.length; i++) if (grid[i] === U) n++; return n; }

  bumpContra(grid: Int8Array, cell: number) {
    if (!this.lastContra) return;
    const [kind, idx] = this.lastContra;
    const { W, H } = this;
    this.bumpInc *= 1.02;
    if (this.bumpInc > 1e9) { for (let i = 0; i < this.activity.length; i++) this.activity[i] *= 1e-9; this.bumpInc = 1; }
    if (kind === 0) { for (let x = 0; x < W; x++) { const i = idx * W + x; if (grid[i] === U) this.activity[i] += this.bumpInc; } }
    else { for (let y = 0; y < H; y++) { const i = y * W + idx; if (grid[i] === U) this.activity[i] += this.bumpInc; } }
    this.activity[cell] += this.bumpInc;
  }

  trial(grid: Int8Array, cell: number, value: number) {
    const g = grid.slice();
    g[cell] = value;
    const [dr, dc] = this.dirtyFor([cell]);
    const status = this.propagate(g, dr, dc);
    if (status === 'contradiction') this.bumpContra(grid, cell);
    return { grid: g, status };
  }

  // Sound probing (singleton consistency with agreement), repeated passes, bounded trials.
  probe(grid: Int8Array, maxTrials: number): string {
    const { W, H } = this;
    let trials = 0;
    this.probeMovedAny = false;
    for (let pass = 0; pass < 8; pass++) {
      const rowUnk = new Int32Array(H), colUnk = new Int32Array(W);
      const cand: number[] = [];
      for (let i = 0; i < grid.length; i++) if (grid[i] === U) { rowUnk[(i / W) | 0]++; colUnk[i % W]++; cand.push(i); }
      const lo = this.beliefLO, act = this.activity;
      if (this.jitter) {
        const key = new Float64Array(grid.length);
        for (const i of cand) key[i] = Math.min(rowUnk[(i / W) | 0], colUnk[i % W]) + this.rng() * this.jitter;
        cand.sort((a, b) => key[a] - key[b] || a - b);
      } else {
        cand.sort((a, b) => {
          const ka = Math.min(rowUnk[(a / W) | 0], colUnk[a % W]), kb = Math.min(rowUnk[(b / W) | 0], colUnk[b % W]);
          return ka - kb || act[b] - act[a] || Math.abs(lo[a]) - Math.abs(lo[b]) || a - b;
        });
      }
      let moved = false;
      for (const cell of cand) {
        if (grid[cell] !== U) continue;
        if (trials >= maxTrials) return 'stuck';
        trials += 2;
        const a = this.trial(grid, cell, F);
        if (a.status === 'budget') return 'budget';
        if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
        const b = this.trial(grid, cell, E);
        if (b.status === 'budget') return 'budget';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') { grid.set(b.grid); moved = true; this.probeMovedAny = true; if (b.status === 'solved') return 'solved'; continue; }
        if (b.status === 'contradiction') { grid.set(a.grid); moved = true; this.probeMovedAny = true; continue; }
        let imp = 0, fa = 0, fb = 0;
        for (let i = 0; i < grid.length; i++) if (grid[i] === U) { if (a.grid[i] !== U) fa++; if (b.grid[i] !== U) fb++; if (a.grid[i] !== U || b.grid[i] !== U) imp++; }
        this.impact[cell] = imp;
        this.fixF[cell] = fa; this.fixE[cell] = fb;
        const changedCells: number[] = [];
        for (let i = 0; i < grid.length; i++) if (grid[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changedCells.push(i); }
        if (changedCells.length) {
          moved = true;
          this.probeMovedAny = true;
          const [dr, dc] = this.dirtyFor(changedCells);
          const st = this.propagate(grid, dr, dc);
          if (st !== 'stuck') return st;
        }
      }
      if (!moved) break;
    }
    return 'stuck';
  }

  // Weighted line DP for BP: wBuf = odds from perpendicular messages; factor->cell log-odds -> loBuf.
  bpLine(ln: Line, L: number) {
    const { start, nextF, nextE, revOff, revList, revMask } = ln;
    const S = this.maxS, fwd = this.fwd, bwd = this.bwd, line = this.lineBuf, w = this.wBuf, lo = this.loBuf;
    const act = this.actList, actCnt = this.actCnt, stamp = this.actStamp, bStamp = this.bStamp;
    fwd[start] = 1;
    act[0] = start; actCnt[0] = 1;
    for (let i = 0; i < L; i++) {
      const v = line[i], wi = w[i], base = i * S, nb = (i + 1) * S;
      const gen = ++this.stampGen;
      let nc = 0, mx = 0;
      const cnt = actCnt[i];
      for (let ai = 0; ai < cnt; ai++) {
        const s = act[base + ai], c = fwd[base + s];
        if (v !== E) { const t = nextF[s]; if (t >= 0) { if (stamp[t] !== gen) { stamp[t] = gen; act[nb + nc++] = t; fwd[nb + t] = c * wi; } else fwd[nb + t] += c * wi; } }
        if (v !== F) { const t = nextE[s]; if (t >= 0) { if (stamp[t] !== gen) { stamp[t] = gen; act[nb + nc++] = t; fwd[nb + t] = c; } else fwd[nb + t] += c; } }
      }
      actCnt[i + 1] = nc;
      if (nc === 0) return false;
      for (let ai = 0; ai < nc; ai++) { const val = fwd[nb + act[nb + ai]]; if (val > mx) mx = val; }
      const inv = 1 / mx;
      for (let ai = 0; ai < nc; ai++) fwd[nb + act[nb + ai]] *= inv;
    }
    const bGen = ++this.bGen;
    for (const a of ln.accept) { bwd[L * S + a] = 1; bStamp[L * S + a] = bGen; }
    let bNext = this.bActA, bNextCnt = 0;
    for (const a of ln.accept) bNext[bNextCnt++] = a;
    let bCur = this.bActB;
    for (let i = L - 1; i >= 0; i--) {
      const v = line[i], wi = w[i], base = i * S, nb = (i + 1) * S;
      const gen = ++this.stampGen;
      let bc = 0, mx = 0;
      const needMask = v === F ? 1 : v === E ? 2 : 3;
      for (let bi = 0; bi < bNextCnt; bi++) {
        const t = bNext[bi];
        for (let ri = revOff[t]; ri < revOff[t + 1]; ri++) {
          if (!(revMask[ri] & needMask)) continue;
          const s = revList[ri];
          if (stamp[s] === gen) continue;
          stamp[s] = gen;
          let c = 0;
          if (v !== E) { const tf = nextF[s]; if (tf >= 0 && bStamp[nb + tf] === bGen) c += wi * bwd[nb + tf]; }
          if (v !== F) { const te = nextE[s]; if (te >= 0 && bStamp[nb + te] === bGen) c += bwd[nb + te]; }
          bwd[base + s] = c;
          bStamp[base + s] = bGen;
          if (c > 0) { bCur[bc++] = s; if (c > mx) mx = c; }
        }
      }
      if (bc === 0) return false;
      const inv = 1 / mx;
      for (let bi = 0; bi < bc; bi++) bwd[base + bCur[bi]] *= inv;
      const tmp = bNext; bNext = bCur; bCur = tmp; bNextCnt = bc;
    }
    for (let i = 0; i < L; i++) {
      const v = line[i];
      if (v === F) { lo[i] = 30; continue; }
      if (v === E) { lo[i] = -30; continue; }
      const base = i * S, nb = (i + 1) * S;
      let zf = 0, ze = 0;
      const cnt = actCnt[i];
      for (let ai = 0; ai < cnt; ai++) {
        const s = act[base + ai], c = fwd[base + s];
        const tf = nextF[s]; if (tf >= 0 && bStamp[nb + tf] === bGen) zf += c * bwd[nb + tf];
        const te = nextE[s]; if (te >= 0 && bStamp[nb + te] === bGen) ze += c * bwd[nb + te];
      }
      lo[i] = clampLO(Math.log(zf + 1e-300) - Math.log(ze + 1e-300));
    }
    return true;
  }

  bpReset() { this.bpRowLO.fill(0); this.bpColLO.fill(0); }


  bp(grid: Int8Array, iters: number, damping: number) {
    const { W, H } = this;
    const ro = this.bpRowLO, co = this.bpColLO;
    const keep = 1 - damping;
    for (let it = 0; it < iters; it++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { const i = y * W + x; this.lineBuf[x] = grid[i]; this.wBuf[x] = Math.exp(co[i]); }
        if (!this.bpLine(this.rows[y], W)) return false;
        for (let x = 0; x < W; x++) { const i = y * W + x; if (grid[i] === U) ro[i] = clampLO(keep * ro[i] + damping * this.loBuf[x]); }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { const i = y * W + x; this.lineBuf[y] = grid[i]; this.wBuf[y] = Math.exp(ro[i]); }
        if (!this.bpLine(this.cols[x], H)) return false;
        for (let y = 0; y < H; y++) { const i = y * W + x; if (grid[i] === U) co[i] = clampLO(keep * co[i] + damping * this.loBuf[y]); }
      }
      this.work += W + H;
      if (this.work > this.budget) return false;
    }
    for (let i = 0; i < grid.length; i++) this.beliefLO[i] = ro[i] + co[i];
    return true;
  }

  // Process one search node: propagate + probe + BP, then compute child grids.
  // Returns {kind:'solved',grid} | {kind:'dead'} | {kind:'budget'} | {kind:'children',children}
  processNode(grid: Int8Array, depth: number, P: P) {
    const [dr, dc] = this.allDirty();
    let st = this.propagate(grid, dr, dc);
    if (st === 'solved') return { kind: 'solved', grid } as const;
    if (st === 'budget') return { kind: 'budget' } as const;
    if (st !== 'stuck') return { kind: 'dead' } as const;
    let unk = this.countUnk(grid);
    if (unk <= P.probeUnk) {
      this.jitter = P.jitter || 0;
      st = this.probe(grid, unk <= (P.tightUnk ?? 500) ? Infinity : P.probeTrials);
      if (st === 'solved') return { kind: 'solved', grid } as const;
      if (st === 'budget') return { kind: 'budget' } as const;
      if (st !== 'stuck') return { kind: 'dead' } as const;
      const [dr2, dc2] = this.allDirty();
      st = this.propagate(grid, dr2, dc2);
      if (st === 'solved') return { kind: 'solved', grid } as const;
      if (st === 'budget') return { kind: 'budget' } as const;
      if (st !== 'stuck') return { kind: 'dead' } as const;
      unk = this.countUnk(grid);
      if (unk === 0) return { kind: 'dead' } as const;
    }
    const bpOk = this.bp(grid, depth === 0 ? P.bpIters0 : P.bpIters, P.damping);
    if (!bpOk) {
      return this.work > this.budget ? { kind: 'budget' } as const : { kind: 'dead' } as const;
    }
    const lo = this.beliefLO;
    const valOf = (i: number) => P.hint ? P.hint[i] : (lo[i] >= 0 ? F : E);
    const cellChildren = (bc: number, bv: number) => {
      const g1 = grid.slice(); g1[bc] = bv;
      const g2 = grid.slice(); g2[bc] = bv === F ? E : F;
      return { kind: 'children', children: [g1, g2] } as const;
    };
    if (P.bpBranch) {
      let bc = -1, ba = -1, bv = F;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== U) continue;
        const a = Math.abs(lo[i]) * (1 + 0.001 * Math.min(100, this.activity[i]));
        if (a > ba) { ba = a; bc = i; bv = valOf(i); }
      }
      if (bc < 0) return { kind: 'dead' } as const;
      return cellChildren(bc, bv);
    }
    if (unk <= (P.tightUnk ?? 500)) {
      let bc = -1, bs = -1, bv = F;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== U) continue;
        const amb = 1 / (1 + Math.exp(Math.abs(lo[i])));
        const sc = this.activity[i] * amb + amb;
        if (sc > bs) { bs = sc; bc = i; bv = valOf(i); }
      }
      if (bc < 0) return { kind: 'dead' } as const;
      return cellChildren(bc, bv);
    }
    // Batch decimation child first, then impact-branch children.
    const batch: [number, number, number][] = [];
    let bestCell = -1, bestConf = -1, bestLO = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== U) continue;
      const a = Math.abs(lo[i]);
      if (a > bestConf) { bestConf = a; bestCell = i; bestLO = lo[i]; }
      if (a >= P.thrLO) batch.push([i, valOf(i), a]);
    }
    if (bestCell < 0) return { kind: 'dead' } as const;
    if (P.jitter) for (const b of batch) b[2] += (this.rng() - 0.5) * P.jitter;
    batch.sort((x, y) => y[2] - x[2] || x[0] - y[0]);
    if (batch.length > P.batchCap) batch.length = P.batchCap;
    if (batch.length === 0) batch.push([bestCell, valOf(bestCell), bestConf]);
    const children: Int8Array[] = [];
    const g = grid.slice();
    const cells: number[] = [];
    for (const [i, v] of batch) { g[i] = v; cells.push(i); }
    const [dr3, dc3] = this.dirtyFor(cells);
    st = this.propagate(g, dr3, dc3);
    if (st === 'solved') return { kind: 'solved', grid: g } as const;
    if (st === 'budget') return { kind: 'budget' } as const;
    if (st === 'stuck') children.push(g);
    let c = batch[batch.length - 1][0], cv = batch[batch.length - 1][1], bs = -1;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== U) continue;
      const amb = 1 / (1 + Math.exp(Math.abs(lo[i])));
      const sc = (this.impact[i] + 1) * amb + this.activity[i] * amb * 0.01;
      if (sc > bs) { bs = sc; c = i; cv = valOf(i); }
    }
    const g1 = grid.slice(); g1[c] = cv;
    const g2 = grid.slice(); g2[c] = cv === F ? E : F;
    children.push(g1, g2);
    return { kind: 'children', children } as const;
  }

  stack: { grid: Int8Array; children: Int8Array[] | null; idx: number }[] | null = null;

  // Resumable DFS. Returns solved grid, 'paused' (budget), or null (tree exhausted).
  searchResumable(rootGrid: Int8Array, P: P): Int8Array | 'paused' | null {
    if (!this.stack) this.stack = [{ grid: rootGrid, children: null, idx: 0 }];
    const stack = this.stack;
    while (stack.length > 0) {
      if (this.work > this.budget) return 'paused';
      const fr = stack[stack.length - 1];
      if (fr.children === null) {
        this.nodesSinceRestart++;
        const r = this.processNode(fr.grid, stack.length - 1, P);
        if (r.kind === 'solved') { this.stack = null; return r.grid; }
        if (r.kind === 'budget') return 'paused';
        if (r.kind === 'dead') { stack.pop(); continue; }
        fr.children = r.children;
        fr.idx = 0;
      }
      if (fr.idx < fr.children.length) {
        const child = fr.children[fr.idx++];
        stack.push({ grid: child, children: null, idx: 0 });
      } else {
        stack.pop();
      }
    }
    this.stack = null;
    return null;
  }

  attemptIdx = 0;
  attemptSpent = 0;
  cumBudget = 0;
  grid0: Int8Array | null = null;

  // --- Min-conflicts local search ---
  lsF = new Int32Array(0); lsB = new Int32Array(0);
  lsBest: Int8Array | null = null;
  lsState: {
    grid: Int8Array; fixed: Uint8Array; tabu: Int32Array; iter: number;
    rowCost: Int32Array; colCost: Int32Array;
    rCF: Float64Array[]; rCE: Float64Array[]; cCF: Float64Array[]; cCE: Float64Array[];
    total: number; bestCost: number; bestGrid: Int8Array; sinceImprove: number;
  } | null = null;

  // Min-plus line DP with active-state lists: min flips to satisfy line; per-cell forced costs cF/cE.
  minLine(ln: Line, L: number, cF: Float64Array, cE: Float64Array) {
    const S = this.maxS, INF = 1e9;
    if (this.lsF.length < (this.maxL + 1) * S) { this.lsF = new Int32Array((this.maxL + 1) * S); this.lsB = new Int32Array((this.maxL + 1) * S); }
    const f = this.lsF, b = this.lsB, line = this.lineBuf;
    const act = this.actList, actCnt = this.actCnt, stamp = this.actStamp, bStamp = this.bStamp;
    const { start, nextF, nextE, revOff, revList, revMask } = ln;
    f.fill(INF, 0, (L + 1) * S); b.fill(INF, 0, (L + 1) * S);
    f[start] = 0;
    act[0] = start; actCnt[0] = 1;
    for (let i = 0; i < L; i++) {
      const base = i * S, nb = (i + 1) * S, v = line[i];
      const cFv = v === F ? 0 : 1, cEv = v === E ? 0 : 1;
      const gen = ++this.stampGen;
      let nc = 0;
      const cnt = actCnt[i];
      for (let ai = 0; ai < cnt; ai++) {
        const s = act[base + ai], val = f[base + s];
        const tf = nextF[s]; if (tf >= 0) { const nv = val + cFv; if (stamp[tf] !== gen) { stamp[tf] = gen; act[nb + nc++] = tf; f[nb + tf] = nv; } else if (nv < f[nb + tf]) f[nb + tf] = nv; }
        const te = nextE[s]; if (te >= 0) { const nv = val + cEv; if (stamp[te] !== gen) { stamp[te] = gen; act[nb + nc++] = te; f[nb + te] = nv; } else if (nv < f[nb + te]) f[nb + te] = nv; }
      }
      actCnt[i + 1] = nc;
    }
    const bGen = ++this.bGen;
    let bNext = this.bActA, bNextCnt = 0;
    for (const a of ln.accept) { b[L * S + a] = 0; bStamp[L * S + a] = bGen; bNext[bNextCnt++] = a; }
    let bCur = this.bActB;
    for (let i = L - 1; i >= 0; i--) {
      const base = i * S, nb = (i + 1) * S, v = line[i];
      const cFv = v === F ? 0 : 1, cEv = v === E ? 0 : 1;
      const gen = ++this.stampGen;
      let bc = 0;
      for (let bi = 0; bi < bNextCnt; bi++) {
        const t = bNext[bi];
        for (let ri = revOff[t]; ri < revOff[t + 1]; ri++) {
          const s = revList[ri];
          if (stamp[s] === gen) continue;
          stamp[s] = gen;
          let best = INF;
          const tf = nextF[s]; if (tf >= 0 && bStamp[nb + tf] === bGen) best = Math.min(best, cFv + b[nb + tf]);
          const te = nextE[s]; if (te >= 0 && bStamp[nb + te] === bGen) best = Math.min(best, cEv + b[nb + te]);
          b[base + s] = best;
          bStamp[base + s] = bGen;
          if (best < INF) bCur[bc++] = s;
        }
      }
      const tmp = bNext; bNext = bCur; bCur = tmp; bNextCnt = bc;
    }
    for (let i = 0; i < L; i++) {
      const base = i * S, nb = (i + 1) * S, v = line[i];
      const cFv = v === F ? 0 : 1, cEv = v === E ? 0 : 1;
      let bf = INF, be = INF;
      const cnt = actCnt[i];
      for (let ai = 0; ai < cnt; ai++) {
        const s = act[base + ai], val = f[base + s];
        const tf = nextF[s]; if (tf >= 0 && bStamp[nb + tf] === bGen) bf = Math.min(bf, val + cFv + b[nb + tf]);
        const te = nextE[s]; if (te >= 0 && bStamp[nb + te] === bGen) be = Math.min(be, val + cEv + b[nb + te]);
      }
      cF[i] = bf; cE[i] = be;
    }
    return b[start];
  }

  lsLineCosts(st: NonNullable<Solver['lsState']>, y: number, x: number) {
    const { W, H } = this;
    if (y >= 0) {
      for (let i = 0; i < W; i++) this.lineBuf[i] = st.grid[y * W + i];
      st.rowCost[y] = this.minLine(this.rows[y], W, st.rCF[y], st.rCE[y]);
    }
    if (x >= 0) {
      for (let i = 0; i < H; i++) this.lineBuf[i] = st.grid[i * W + x];
      st.colCost[x] = this.minLine(this.cols[x], H, st.cCF[x], st.cCE[x]);
    }
  }

  localSearch(grid0: Int8Array) {
    const { W, H } = this;
    let st = this.lsState;
    if (!st) {
      const grid = grid0.slice();
      const fixed = new Uint8Array(W * H);
      for (let i = 0; i < grid.length; i++) if (grid[i] !== U) fixed[i] = 1;
      this.bpReset();
      this.bp(grid, 16, 0.5);
      for (let i = 0; i < grid.length; i++) if (grid[i] === U) grid[i] = this.beliefLO[i] >= 0 ? F : E;
      st = {
        grid, fixed, tabu: new Int32Array(W * H).fill(-1000000000), iter: 0,
        rowCost: new Int32Array(H), colCost: new Int32Array(W),
        rCF: Array.from({ length: H }, () => new Float64Array(W)),
        rCE: Array.from({ length: H }, () => new Float64Array(W)),
        cCF: Array.from({ length: W }, () => new Float64Array(H)),
        cCE: Array.from({ length: W }, () => new Float64Array(H)),
        total: 0, bestCost: Infinity, bestGrid: grid.slice(), sinceImprove: 0,
      };
      for (let y = 0; y < H; y++) { this.work++; this.lsLineCosts(st, y, -1); }
      for (let x = 0; x < W; x++) { this.work++; this.lsLineCosts(st, -1, x); }
      st.total = st.rowCost.reduce((a, c) => a + c, 0) + st.colCost.reduce((a, c) => a + c, 0);
      st.bestCost = st.total;
      this.lsState = st;
    }
    const tenure = 12;
    for (;;) {
      if (st.total === 0) { if (this.verify(st.grid)) return st.grid; }
      if (this.work > this.budget) { this.lsBest = st.bestGrid; return 'paused' as const; }
      // pick best flip among cells in violated lines
      let bestI = -1, bestGain = -Infinity, ties = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if (st.rowCost[y] === 0 && st.colCost[x] === 0) continue;
          const i = y * W + x;
          if (st.fixed[i]) continue;
          const v = st.grid[i];
          const gainR = st.rowCost[y] + 1 - (v === F ? st.rCE[y][x] : st.rCF[y][x]);
          const gainC = st.colCost[x] + 1 - (v === F ? st.cCE[x][y] : st.cCF[x][y]);
          const gain = gainR + gainC;
          const isTabu = st.iter - st.tabu[i] < tenure;
          if (isTabu && st.total - gain >= st.bestCost) continue;
          if (gain > bestGain) { bestGain = gain; bestI = i; ties = 1; }
          else if (gain === bestGain) { ties++; if (this.rng() < 1 / ties) bestI = i; }
        }
      }
      if (bestI < 0) {
        // all candidates tabu: flip a random non-fixed cell in a violated line
        const viol: number[] = [];
        for (let y = 0; y < H; y++) if (st.rowCost[y] > 0) viol.push(y);
        if (!viol.length) return 'paused' as const;
        const y = viol[Math.floor(this.rng() * viol.length)];
        const xs: number[] = [];
        for (let x = 0; x < W; x++) if (!st.fixed[y * W + x]) xs.push(x);
        if (!xs.length) return 'paused' as const;
        bestI = y * W + xs[Math.floor(this.rng() * xs.length)];
      } else if (bestGain <= 0 && this.rng() < 0.3) {
        // random walk step
        const viol: number[] = [];
        for (let y = 0; y < H; y++) if (st.rowCost[y] > 0) viol.push(y);
        const y = viol[Math.floor(this.rng() * viol.length)];
        const xs: number[] = [];
        for (let x = 0; x < W; x++) if (!st.fixed[y * W + x]) xs.push(x);
        if (xs.length) bestI = y * W + xs[Math.floor(this.rng() * xs.length)];
      }
      const y = Math.floor(bestI / W), x = bestI % W;
      st.grid[bestI] = st.grid[bestI] === F ? E : F;
      st.tabu[bestI] = st.iter;
      st.iter++;
      const oldT = st.total;
      this.work += 5;
      const oldR = st.rowCost[y], oldC = st.colCost[x];
      this.lsLineCosts(st, y, x);
      st.total += (st.rowCost[y] - oldR) + (st.colCost[x] - oldC);
      if (st.total < st.bestCost) { st.bestCost = st.total; st.bestGrid = st.grid.slice(); st.sinceImprove = 0; }
      else st.sinceImprove++;
      if (st.sinceImprove > 3000) {
        st.grid = st.bestGrid.slice();
        const k = 8 + Math.floor(this.rng() * 24);
        for (let j = 0; j < k; j++) {
          const i = Math.floor(this.rng() * st.grid.length);
          if (!st.fixed[i]) st.grid[i] = st.grid[i] === F ? E : F;
        }
        st.tabu.fill(-1000000000);
        for (let yy = 0; yy < H; yy++) { this.work++; this.lsLineCosts(st, yy, -1); }
        for (let xx = 0; xx < W; xx++) { this.work++; this.lsLineCosts(st, -1, xx); }
        st.total = st.rowCost.reduce((a, c) => a + c, 0) + st.colCost.reduce((a, c) => a + c, 0);
        st.sinceImprove = 0;
        void oldT;
      }
    }
  }

  solveInstance(budget: number, seed: number) {
    if (!this.grid0) {
      this.grid0 = new Int8Array(this.W * this.H);
      this.budget = this.work + budget;
      const [dr, dc] = this.allDirty();
      const st = this.propagate(this.grid0, dr, dc);
      if (st === 'solved') return { grid: this.grid0, solved: true };
      if (st === 'contradiction') return { grid: this.grid0, solved: false };
    }
    const baseP: P = { damping: 0.5, thrLO: Math.log(1999), batchCap: 64, bpIters0: 16, bpIters: 8, probeUnk: 5000, probeTrials: 800 };
    const attempts: { cap: number; P: P; ls?: boolean }[] = [
      { cap: 235000, P: { ...baseP } },
      { cap: 405000, P: { damping: 0.5, thrLO: Math.log(1999), batchCap: 64, bpIters0: 16, bpIters: 4, probeUnk: 1200, probeTrials: 400, tightUnk: 900, bpBranch: true } },
      { cap: 540000, P: { ...baseP }, ls: true },
      { cap: 740000, P: this.lsBest ? { ...baseP, hint: this.lsBest } : { ...baseP, jitter: 10, damping: 0.4 } },
      { cap: 800000, P: { damping: 0.3, thrLO: Math.log(1999), batchCap: 64, bpIters0: 20, bpIters: 6, probeUnk: 1200, probeTrials: 400, tightUnk: 900, bpBranch: true, jitter: 6 } },
    ];
    let budgetLeft = budget;
    while (this.attemptIdx < attempts.length && budgetLeft > 0) {
      const at = attempts[this.attemptIdx];
      const avail = Math.min(at.cap - this.attemptSpent, budgetLeft);
      if (avail <= 0) { this.attemptIdx++; this.attemptSpent = 0; this.stack = null; this.lsState = null; continue; }
      const before = this.work;
      this.budget = before + avail;
      if (!this.stack && !this.lsState) {
        this.rngState = (seed + this.attemptIdx * 7919) >>> 0 || 1;
        this.bpReset();
      }
      const r = at.ls ? this.localSearch(this.grid0) : this.searchResumable(this.grid0.slice(), at.P);
      const delta = this.work - before;
      this.attemptSpent += delta;
      budgetLeft -= delta;
      if (r && r !== 'paused' && this.verify(r)) return { grid: r, solved: true };
      if (r === null) { this.attemptIdx++; this.attemptSpent = 0; this.stack = null; this.lsState = null; }
      else break; // paused: resume same attempt next call
    }
    return { grid: this.grid0, solved: false };
  }
}

function parsePuzzle(text: string) {
  const l = text.trim().split('\n');
  const [w, h] = l[0].split(' ').map(Number);
  const c = (s: string) => s.trim() === '0' ? [] : s.trim().split(' ').map(Number);
  return { w, h, rows: l.slice(1, 1 + h).map(c), cols: l.slice(1 + h, 1 + h + w).map(c) };
}

function hashText(s: string) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const TOTAL_WORK = 800000;

const ids = readdirSync(I).sort();
const insts = ids.map(id => {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  return { id, p, seed: hashText(text), solver: new Solver(p.w, p.h, p.rows, p.cols), grid: null as Int8Array | null, solved: false };
});

let remaining = TOTAL_WORK;
const weights = insts.map(x => Math.pow(x.p.w * x.p.h, 1.5));
const passFrac = [0.55, 0.25, 0.12, 0.08];
for (let pass = 0; pass < 4 && remaining > 0; pass++) {
  const open = insts.filter(x => !x.solved);
  if (open.length === 0) break;
  const pool = pass === 3 ? remaining : Math.floor(TOTAL_WORK * passFrac[pass]);
  const wOpen = open.reduce((a, x) => a + weights[insts.indexOf(x)], 0);
  for (const x of open) {
    if (remaining <= 0) break;
    const share = Math.max(4000, Math.floor(pool * weights[insts.indexOf(x)] / wOpen));
    const slice = Math.min(remaining, share);
    const before = x.solver.work;
    const r = x.solver.solveInstance(slice, x.seed + pass * 104729);
    remaining -= x.solver.work - before;
    if (r.solved) { x.solved = true; x.grid = r.grid; }
    else if (!x.grid) x.grid = r.grid;
  }
}

for (const x of insts) {
  const grid = x.grid ?? new Int8Array(x.p.w * x.p.h);
  const rows: string[] = [];
  for (let y = 0; y < x.p.h; y++) {
    let row = '';
    for (let xx = 0; xx < x.p.w; xx++) row += grid[y * x.p.w + xx] === F ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, x.id), { recursive: true });
  writeFileSync(join(O, x.id, 'solution.txt'), rows.join('\n') + '\n');
}

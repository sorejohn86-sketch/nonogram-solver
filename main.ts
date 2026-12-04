// Nonogram solver: exact line solving by dynamic programming, iterative
// propagation, probing, and depth-first search over whole-line placements.
//
// Determinism: every choice is made in a fixed order and every budget is
// counted in work units (line solves / search nodes), never in wall time.
// The program reads no clock, no environment value as a source of variation,
// and no file outside /input and its own /bot directory.
//
// Usage: node main.ts  (reads $MAKEFUN_INPUT_DIR or /input, writes
// $MAKEFUN_OUTPUT_DIR or /output, one solution.txt per instance id.)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budget per puzzle, in line solves, by grid size. The whole set is
// also capped by a global work budget so a run can never run away.
const GLOBAL_WORK_BUDGET = 1000000;
function puzzleBudget(cells) {
  if (cells <= 700) return 40000;
  if (cells <= 1600) return 150000;
  if (cells <= 2600) return 200000;
  return 250000;
}

// ---------------------------------------------------------------- parsing
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ------------------------------------------------------- line DP analysis
// One line analysed exactly: every placement of its blocks consistent with
// the known cells is weighed. fwd[j][i] = blocks 0..j-1 fit in [0, i);
// bwd[j][i] = blocks j..k-1 fit in [i, L). Scratch buffers are reused.
class LineDP {
  constructor(maxL, maxK) {
    this.maxL = maxL;
    this.maxK = maxK;
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.cnt = new Int32Array((maxK + 1) * (maxL + 1));
    this.canEmpty = new Uint8Array(maxL);
    this.fillMark = new Int32Array(maxL + 1);
    this.lineBuf = new Int8Array(maxL);
    this.outBuf = new Int8Array(maxL);
    this.colBuf = new Int8Array(maxL);
    this.colOut = new Int8Array(maxL);
  }

  // Analyse `line` (length L) against `clue`. Returns false on contradiction
  // (no placement fits); on success `out` holds the forced cells.
  analyse(line, clue, out) {
    const L = line.length;
    const k = clue.length;
    const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = this;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    // Slots fwd[j][0] (j >= 1) are never written by the loop below, and the
    // scratch buffer is reused across lines: zero them explicitly, or stale
    // values from a previous line would invent placements that do not exist.
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] && line[i - 1] !== FILLED) ok = 1;
        else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) ok = fwd[s] ? 1 : 0;
            else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] ? 1 : 0;
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W1 + L]) return false;
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    // Likewise bwd[j][L] (j < k): no block fits in an empty suffix.
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
        else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] ? 1 : 0;
          }
        }
        bwd[base + i] = ok;
      }
    }
    canEmpty.fill(0, 0, L);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0
          ? fwd[s]
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1];
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? bwd[k * W2 + e]
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1];
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  // Number of placements of `clue` on `line`, capped at cap (returns cap+1
  // when there are more). Uses the prefix sums left by analyse() or by a
  // fresh prefix computation when analyse() was not just run on this line.
  countPlacements(line, clue, cap) {
    const L = line.length;
    const k = clue.length;
    const { emptyBefore, filledBefore, cnt } = this;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) cnt[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = 0;
        if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
        }
        cnt[base + i] = v > cap ? cap + 1 : v;
      }
    }
    return cnt[k * W1 + L];
  }

  // All placements (up to `limit`) of `clue` on `line`, as arrays of
  // FILLED/EMPTY. Requires analyse() to have just run on the same line and
  // clue (its fwd/bwd tables are used for pruning).
  enumeratePlacements(line, clue, limit) {
    const L = line.length;
    const k = clue.length;
    const { emptyBefore, filledBefore, fwd, bwd } = this;
    const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
    const W1 = L + 1;
    const W2 = L + 2;
    const out = [];
    const cur = new Int8Array(L).fill(EMPTY);
    const gen = (j, pos) => {
      if (out.length >= limit) return;
      if (j === k) {
        // pos can be L+1 when the last block ends exactly at the line's
        // end; there are no cells left to check then.
        if (pos > L || noFilled(pos, L)) out.push(cur.slice());
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        // Cells [pos, s) stay empty: a filled cell there rules out this
        // start and every later one.
        if (s > pos && line[s - 1] === FILLED) break;
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0
          ? noFilled(0, s)
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1];
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? noFilled(e, L)
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1];
        if (!right) continue;
        for (let t = s; t < e; t++) cur[t] = FILLED;
        gen(j + 1, e + 1);
        for (let t = s; t < e; t++) cur[t] = EMPTY;
        if (out.length >= limit) return;
      }
    };
    gen(0, 0);
    return out;
  }
}

// ------------------------------------------------------------ propagation
// Line solving to a fixed point on `grid` (changed in place). `state` holds
// the work counter and budget. Returns 'solved' | 'stuck' | 'contradiction'
// | 'budget' (budget exhausted).
function propagate(puzzle, grid, dp, state, dirtyRows, dirtyCols) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = dp.lineBuf;
  const rowOut = dp.outBuf;
  const colBuf = dp.colBuf;
  const colOut = dp.colOut;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++state.work > state.budget) return 'budget';
      // The scratch buffers are maxL long; analyse() takes the line's
      // length from its argument, so pass exactly this line's cells.
      if (!dp.analyse(rowBuf.subarray(0, W), rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++state.work > state.budget) return 'budget';
      if (!dp.analyse(colBuf.subarray(0, H), cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return 'stuck';
  }
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

// ---------------------------------------------------------------- probing
// One probing pass over the unknown cells (row-major): each cell is tried
// both ways on a copy; a value that contradicts is ruled out, and cells both
// trials agree on are set. Returns 'solved' | 'stuck' | 'contradiction' |
// 'budget'. Only run while the work budget allows.
function probeTrial(puzzle, grid, cell, value, dp, state) {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const status = propagate(puzzle, g, dp, state, dr, dc);
  return { grid: g, status };
}

function probe(puzzle, grid, dp, state) {
  // Settle the grid first (all lines dirty), exactly as the trials below
  // assume: a trial starts from a propagated grid, so its own propagation
  // only has to follow the trial cell.
  const first = propagate(puzzle, grid, dp, state);
  if (first !== 'stuck') return first;
  const { width: W } = puzzle;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (state.work > state.budget) return 'budget';
      const a = probeTrial(puzzle, grid, cell, FILLED, dp, state);
      if (a.status === 'budget') return 'budget';
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = probeTrial(puzzle, grid, cell, EMPTY, dp, state);
      if (b.status === 'budget') return 'budget';
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return 'contradiction';
      }
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
        continue;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        const st = propagate(puzzle, grid, dp, state);
        if (st !== 'stuck') return st;
        moved = true;
      }
    }
  }
  return 'stuck';
}

// ------------------------------------------------------------------- search
// Depth-first search over whole-line placements: at each node propagate,
// then branch on the line (row or column) with the fewest placements. A
// line with at most PLACEMENT_LIMIT placements is branched over its
// placements; otherwise its first unknown cell is branched on.
const PLACEMENT_CAP = 9;
const PLACEMENT_LIMIT = 8;

function chooseBranch(puzzle, grid, dp) {
  const { width: W, height: H, rows, cols } = puzzle;
  // Rank lines by unknown count (cheap), then count placements only for
  // the few most constrained candidates.
  const cands = [];
  const lineBuf = new Int8Array(Math.max(W, H));
  const scan = (kind, index, line, clue) => {
    let unknown = 0;
    for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unknown++;
    if (unknown === 0) return;
    cands.push({ kind, index, unknown, line: line.slice(), clue });
  };
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) lineBuf[x] = grid[y * W + x];
    scan('row', y, lineBuf.subarray(0, W), rows[y]);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
    scan('col', x, lineBuf.subarray(0, H), cols[x]);
  }
  if (cands.length === 0) return null;
  cands.sort((a, b) => a.unknown - b.unknown);
  const top = cands.slice(0, 6);
  let best = null;
  for (const c of top) {
    const count = dp.countPlacements(c.line, c.clue, PLACEMENT_CAP);
    if (count < 2) continue;
    if (!best || count < best.count) best = { ...c, count };
  }
  // No candidate line has a countable few placements: branch on a single
  // cell of the most constrained line instead.
  if (!best) return { ...cands[0], count: PLACEMENT_CAP + 1 };
  return best;
}

function search(puzzle, grid, dp, state, useProbe) {
  const { width: W, height: H } = puzzle;
  const visit = (g) => {
    if (state.work > state.budget || state.nodes >= state.nodeBudget) return 'budget';
    state.nodes++;
    // Probing at a node is far stronger than propagation alone, but it
    // costs a full probing pass per node: only worth it when the grid is
    // already mostly settled (the caller decides by unknown count).
    const st = useProbe ? probe(puzzle, g, dp, state) : propagate(puzzle, g, dp, state);
    if (st === 'budget') return 'budget';
    if (st === 'solved') {
      grid.set(g);
      return 'solved';
    }
    if (st === 'contradiction') return 'contradiction';
    const branch = chooseBranch(puzzle, g, dp);
    if (!branch) return 'contradiction';
    if (branch.count <= PLACEMENT_LIMIT) {
      // Re-analyse the branch line so enumeratePlacements can use its
      // fwd/bwd tables.
      const ok = dp.analyse(branch.line, branch.clue, dp.outBuf);
      if (!ok) return 'contradiction';
      const placements = dp.enumeratePlacements(branch.line, branch.clue, branch.count);
      for (const p of placements) {
        const g2 = g.slice();
        if (branch.kind === 'row') {
          for (let x = 0; x < W; x++) g2[branch.index * W + x] = p[x];
        } else {
          for (let y = 0; y < H; y++) g2[y * W + branch.index] = p[y];
        }
        const r = visit(g2);
        if (r === 'solved' || r === 'budget') return r;
      }
      return 'contradiction';
    }
    // Too many placements: branch on the first unknown cell of the line.
    let cell = -1;
    if (branch.kind === 'row') {
      for (let x = 0; x < W; x++) {
        if (g[branch.index * W + x] === UNKNOWN) {
          cell = branch.index * W + x;
          break;
        }
      }
    } else {
      for (let y = 0; y < H; y++) {
        if (g[y * W + branch.index] === UNKNOWN) {
          cell = y * W + branch.index;
          break;
        }
      }
    }
    for (const v of [FILLED, EMPTY]) {
      const g2 = g.slice();
      g2[cell] = v;
      const r = visit(g2);
      if (r === 'solved' || r === 'budget') return r;
    }
    return 'contradiction';
  };
  return visit(grid.slice());
}

// -------------------------------------------------------------- per puzzle
function solvePuzzle(puzzle, state) {
  const { width: W, height: H } = puzzle;
  const maxK = Math.max(
    0,
    ...puzzle.rows.map((c) => c.length),
    ...puzzle.cols.map((c) => c.length),
  );
  const dp = new LineDP(Math.max(W, H), maxK);
  const grid = new Int8Array(W * H);
  state.nodes = 0;
  state.nodeBudget = state.budget;
  let st = propagate(puzzle, grid, dp, state);
  if (st === 'solved') return { grid, solved: true, work: state.work };
  if (st === 'contradiction' || st === 'budget') {
    return { grid, solved: false, work: state.work };
  }
  // A full probing pass at the root: on puzzles it cracks, it settles
  // almost everything (and the search below then finishes in a few nodes);
  // on puzzles it cannot move, it costs a bounded share of the budget.
  st = probe(puzzle, grid, dp, state);
  if (st === 'solved') return { grid, solved: true, work: state.work };
  if (st === 'contradiction' || st === 'budget') {
    return { grid, solved: false, work: state.work };
  }
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  st = search(puzzle, grid, dp, state, unknown < 500);
  if (st === 'solved') return { grid, solved: true, work: state.work };
  return { grid, solved: false, work: state.work };
}

// --------------------------------------------------------------------- main
const ids = readdirSync(INPUT_DIR).sort();
let globalWork = 0;
for (const id of ids) {
  const puzzle = readPuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const cells = puzzle.width * puzzle.height;
  const budget = Math.min(
    puzzleBudget(cells),
    Math.max(0, GLOBAL_WORK_BUDGET - globalWork),
  );
  const state = { work: 0, budget, nodes: 0, nodeBudget: 0 };
  const { grid, solved } = solvePuzzle(puzzle, state);
  globalWork += state.work;
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}

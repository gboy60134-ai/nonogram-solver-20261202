// Nonogram solver for nonogram-solver-01-run-20261202.
//
// One program answers 10 drawn nonograms in a single run of at most 60 seconds.
// Every puzzle is worth 100,000 points and only a grid that satisfies every clue
// scores, so this solver is built to finish puzzles, not to guess at them:
//
//   1. Exact line solving: a forward/backward placement DP per line, run to a
//      fixed point over dirty rows and columns, so every cell the clues alone
//      settle is settled.
//   2. Depth-first search branching on whole line placements: at a stuck node
//      the line with the fewest feasible placements (among the lines with the
//      fewest unknown cells) is picked, its placements are enumerated, and
//      each placement is tried in turn. One placement fixes a whole line at
//      once, which prunes far harder than guessing one cell. When a line is
//      too wide to enumerate, the solver probes single cells instead: each
//      unknown cell is tried both ways, and a value that contradicts the
//      clues forces the other. That probing is what cracks the mid-size
//      puzzles the placement search alone leaves behind.
//   3. A deterministic work budget: work is counted in line-DP calls, never in
//      wall-clock time, so two runs of the same input write identical bytes
//      (the rules forbid reading the clock as a source of variation, and a
//      clock cut-off would answer differently from run to run). A puzzle that
//      spends its budget is answered with its best partial grid, so the run
//      always finishes and the other puzzles still score.
//
// The budget is shared across the set: small puzzles are cheap and solve in a
// few hundred line solves, the big 60-70 puzzles get the bulk of it.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Total line-DP calls the whole set may spend, and the per-puzzle caps by
// size class. Calibrated on the practice set: the full run stays well inside
// the 60 second wall on one CPU while the big puzzles get room to search.
const TOTAL_WORK = 800000;
const CAP_SMALL = 30000;
const CAP_MID = 250000;
const CAP_BIG = 180000;
// A branch line with more placements than this is too wide to probe: the
// solver falls back to guessing one of its cells instead.
const PROBE_MAX = 16;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height!).map(clue);
  const cols = lines.slice(1 + height!, 1 + height! + width!).map(clue);
  return { width: width!, height: height!, rows, cols };
}

/** The clues of one line of cells. */
function lineClue(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Whether a finished grid satisfies every clue. */
function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!sameClue(lineClue(line.subarray(0, W)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!sameClue(lineClue(line.subarray(0, H)), p.cols[x]!)) return false;
  }
  return true;
}

/**
 * The line DP: forward/backward placement tables for one line, with scratch
 * buffers allocated once and reused, so a line solve allocates nothing.
 * fwd[j][i]: the first j blocks fit inside cells [0, i).
 * bwd[j][i]: blocks j..k-1 fit inside cells [i, L).
 */
class LineDP {
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private ways: Uint32Array;
  private mark: Int32Array;
  private mayEmpty: Uint8Array;
  private emptyPref: Int32Array;
  private filledPref: Int32Array;

  constructor(maxLen: number) {
    const B = maxLen + 1;
    this.fwd = new Uint8Array(B * B);
    this.bwd = new Uint8Array(B * (maxLen + 2));
    this.ways = new Uint32Array(B * B);
    this.mark = new Int32Array(maxLen + 1);
    this.mayEmpty = new Uint8Array(maxLen);
    this.emptyPref = new Int32Array(maxLen + 1);
    this.filledPref = new Int32Array(maxLen + 1);
  }

  /** Build the placement tables for `line` against `clue`. False when no placement fits. */
  private build(line: Int8Array, clue: number[]): boolean {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) {
      this.emptyPref[i + 1] = this.emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledPref[i + 1] = this.filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number) => this.emptyPref[b] - this.emptyPref[a] === 0;
    const noFilled = (a: number, b: number) => this.filledPref[b] - this.filledPref[a] === 0;
    for (let i = 0; i <= L; i++) this.fwd[i] = noFilled(0, i) ? 1 : 0;
    // fwd[j][0] is 0 for j >= 1 (no blocks fit in zero cells): the recurrence
    // reads it, so it must be set, never left over from an earlier line.
    for (let j = 1; j <= k; j++) this.fwd[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const row = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = this.fwd[row + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = this.fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && this.fwd[prev + s - 1] === 1;
        }
        this.fwd[row + i] = ok ? 1 : 0;
      }
    }
    if (this.fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2;
    for (let i = 0; i <= L; i++) this.bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    // bwd[j][L] is 0 for j < k (blocks cannot fit past the line's end): the
    // recurrence reads it, so it must be set, never left over.
    for (let j = 0; j < k; j++) this.bwd[j * W2 + L] = 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const row = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && this.bwd[row + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = this.bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && this.bwd[next + e + 1] === 1;
        }
        this.bwd[row + i] = ok ? 1 : 0;
      }
    }
    return true;
  }

  /**
   * The consensus of every placement of `clue` on `line`, written into `out`:
   * cells every placement agrees on. False when no placement fits, or when
   * some cell can be neither filled nor empty.
   */
  consensus(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    if (!this.build(line, clue)) return false;
    const W1 = L + 1;
    const W2 = L + 2;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        this.mayEmpty[c] = 0;
        continue;
      }
      let e = 0;
      for (let j = 0; j <= k; j++) {
        if (this.fwd[j * W1 + c] === 1 && this.bwd[j * W2 + c + 1] === 1) {
          e = 1;
          break;
        }
      }
      this.mayEmpty[c] = e;
    }
    this.mark.fill(0);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (this.emptyPref[s + len] - this.emptyPref[s] !== 0) continue;
        const left = j === 0
          ? this.fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && this.fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? this.bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && this.bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        this.mark[s]++;
        this.mark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.mark[c];
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      const f = run > 0;
      const e = this.mayEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** How many placements of `clue` fit `line`, capped at cap + 1. */
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) {
      this.emptyPref[i + 1] = this.emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledPref[i + 1] = this.filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noFilled = (a: number, b: number) => this.filledPref[b] - this.filledPref[a] === 0;
    const ways = this.ways;
    for (let i = 0; i <= L; i++) ways[i] = noFilled(0, i) ? 1 : 0;
    // ways[j][0] is 0 for j >= 1, for the same reason as fwd[j][0] above.
    for (let j = 1; j <= k; j++) ways[j * W1] = 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const row = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? ways[row + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && this.emptyPref[i] - this.emptyPref[s] === 0) {
          if (j === 1) n += ways[s];
          else if (s >= 1 && line[s - 1] !== FILLED) n += ways[prev + s - 1];
        }
        ways[row + i] = n > cap ? cap + 1 : n;
      }
    }
    return ways[k * W1 + L];
  }

  /**
   * Every placement of `clue` on `line`, in start order, as full cell arrays.
   * The placements are materialised up front: the caller recurses into the
   * search with them, and the search reuses this object's scratch buffers,
   * so a lazy enumerator would read tables the search had overwritten.
   */
  allPlacements(line: Int8Array, clue: number[]): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    if (!this.build(line, clue)) return [];
    const W2 = L + 2;
    const place = new Int8Array(L).fill(EMPTY);
    const found: Int8Array[] = [];
    // rec(j, pos, prevEnd): place block j at a start s >= pos, where prevEnd
    // is where the previous block ended (0 for the first). The cells
    // [prevEnd, s) become empty, so they must hold no filled cell: a table
    // lookup (fwd[j][s-1]) would only say some arrangement fits there, not
    // the one already chosen, and admits placements that strand a filled
    // cell in the gap. The suffix check stays table-based: it only prunes
    // starts no completion can follow.
    const rec = (j: number, pos: number, prevEnd: number): void => {
      if (j === k) {
        found.push(place.slice());
        return;
      }
      const len = clue[j]!;
      for (let s = pos; s + len <= L; s++) {
        if (this.emptyPref[s + len] - this.emptyPref[s] !== 0) continue;
        if (this.filledPref[s] - this.filledPref[prevEnd] !== 0) continue;
        const e = s + len;
        const right = j === k - 1
          ? this.bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && this.bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        for (let c = s; c < e; c++) place[c] = FILLED;
        rec(j + 1, e + 1, e);
        for (let c = s; c < e; c++) place[c] = EMPTY;
      }
    };
    rec(0, 0, 0);
    return found;
  }
}

/** One puzzle's solver: propagation plus placement-branching search. */
class PuzzleSolver {
  private p: Puzzle;
  private dp: LineDP;
  private lineBuf: Int8Array;
  private outBuf: Int8Array;
  private work = 0;
  private limit: number;
  private spent = false;

  constructor(p: Puzzle, limit: number) {
    this.p = p;
    this.dp = new LineDP(Math.max(p.width, p.height));
    this.lineBuf = new Int8Array(Math.max(p.width, p.height));
    this.outBuf = new Int8Array(Math.max(p.width, p.height));
    this.limit = limit;
  }

  get workSpent(): number {
    return this.work;
  }

  get exhausted(): boolean {
    return this.spent;
  }

  /** One unit of work, with the budget enforced. False when the budget is out. */
  private tick(): boolean {
    if (++this.work > this.limit) {
      this.spent = true;
      return false;
    }
    return true;
  }

  private unknownsInLine(grid: Int8Array, isRow: boolean, index: number): number {
    const { width: W, height: H } = this.p;
    let n = 0;
    if (isRow) {
      for (let x = 0; x < W; x++) if (grid[index * W + x] === UNKNOWN) n++;
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + index] === UNKNOWN) n++;
    }
    return n;
  }

  private extractLine(grid: Int8Array, isRow: boolean, index: number): Int8Array {
    const { width: W, height: H } = this.p;
    if (isRow) {
      for (let x = 0; x < W; x++) this.lineBuf[x] = grid[index * W + x];
      return this.lineBuf.subarray(0, W);
    }
    for (let y = 0; y < H; y++) this.lineBuf[y] = grid[y * W + index];
    return this.lineBuf.subarray(0, H);
  }

  /**
   * Line solving to a fixed point on `grid`, from the dirty lines given.
   * 'solved' | 'stuck' | 'contradiction'. A fully known dirty line is still
   * solved: it is a feasibility check, and catching a contradiction early
   * keeps dead subtrees from being searched.
   */
  propagate(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): string {
    const { width: W, height: H, rows, cols } = this.p;
    for (let more = true; more;) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        const line = this.extractLine(grid, true, y);
        if (!this.tick()) return 'stuck';
        if (!this.dp.consensus(line, rows[y]!, this.outBuf)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.outBuf[x] !== line[x]) {
            grid[y * W + x] = this.outBuf[x];
            colDirty[x] = 1;
            more = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        const line = this.extractLine(grid, false, x);
        if (!this.tick()) return 'stuck';
        if (!this.dp.consensus(line, cols[x]!, this.outBuf)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.outBuf[y] !== line[y]) {
            grid[y * W + x] = this.outBuf[y];
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return verifyGrid(this.p, grid) ? 'solved' : 'contradiction';
  }

  /**
   * The best line to probe or branch on: among the lines with the fewest
   * unknown cells, the one with the fewest feasible placements. A line with
   * two placements is a near coin flip whatever its unknown count, while a
   * line with few unknowns can still hide dozens of placements.
   */
  private pickBranchLine(grid: Int8Array): { isRow: boolean; index: number; count: number } {
    const { width: W, height: H } = this.p;
    const cands: { isRow: boolean; index: number; unknowns: number }[] = [];
    for (let y = 0; y < H; y++) {
      const n = this.unknownsInLine(grid, true, y);
      if (n > 0) cands.push({ isRow: true, index: y, unknowns: n });
    }
    for (let x = 0; x < W; x++) {
      const n = this.unknownsInLine(grid, false, x);
      if (n > 0) cands.push({ isRow: false, index: x, unknowns: n });
    }
    cands.sort((a, b) => a.unknowns - b.unknowns || (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1));
    let best = cands[0]!;
    let bestCount = Infinity;
    for (const c of cands.slice(0, 8)) {
      const cells = this.extractLine(grid, c.isRow, c.index);
      const clue = c.isRow ? this.p.rows[c.index]! : this.p.cols[c.index]!;
      if (!this.tick()) break;
      const n = this.dp.countPlacements(cells, clue, PROBE_MAX + 1);
      if (n < bestCount || (n === bestCount && c.unknowns < best.unknowns)) {
        bestCount = n;
        best = c;
      }
      if (bestCount <= 2) break;
    }
    return { isRow: best.isRow, index: best.index, count: bestCount };
  }

  /**
   * Dirty lines from cells that changed: only a line holding a changed cell
   * can gain information, so propagation re-solves just those. Marking every
   * crossing line dirty instead costs a hundred line solves per branch.
   */
  private dirtyFromChanges(changed: number[]): { r: Uint8Array; c: Uint8Array } {
    const { width: W, height: H } = this.p;
    const r = new Uint8Array(H);
    const c = new Uint8Array(W);
    for (const cell of changed) {
      r[(cell / W) | 0] = 1;
      c[cell % W] = 1;
    }
    return { r, c };
  }

  /**
   * Probe the branch line: try every one of its placements, propagating each.
   * Placements that contradict are discarded; the cells all survivors agree
   * on are forced in `grid`. Returns 'solved' (a placement finished the
   * puzzle), 'contradiction' (no placement survives), 'progress' (cells were
   * forced — propagate again), 'skip' (too many placements to probe), or
   * { stuck, survivors } when several placements survive and agree on
   * nothing new — the caller then branches over the survivors, which are
   * already propagated to a fixed point.
   */
  private probeBranch(grid: Int8Array): string | { stuck: true; survivors: Int8Array[] } {
    const { width: W } = this.p;
    const line = this.pickBranchLine(grid);
    const cells = this.extractLine(grid, line.isRow, line.index);
    const clue = line.isRow ? this.p.rows[line.index]! : this.p.cols[line.index]!;
    const nPlace = line.count;
    if (nPlace === 0) return 'contradiction';
    if (nPlace > PROBE_MAX) return 'skip';
    if (!this.tick()) return 'contradiction';
    const placements = this.dp.allPlacements(cells, clue);
    const survivors: Int8Array[] = [];
    for (const place of placements) {
      if (this.spent) return 'contradiction';
      const child = grid.slice();
      const changed: number[] = [];
      const len = place.length;
      if (line.isRow) {
        for (let x = 0; x < len; x++) {
          const cell = line.index * W + x;
          if (place[x] !== child[cell]) {
            child[cell] = place[x]!;
            changed.push(cell);
          }
        }
      } else {
        for (let y = 0; y < len; y++) {
          const cell = y * W + line.index;
          if (place[y] !== child[cell]) {
            child[cell] = place[y]!;
            changed.push(cell);
          }
        }
      }
      const dirty = this.dirtyFromChanges(changed);
      const status = this.propagate(child, dirty.r, dirty.c);
      if (status === 'solved') {
        grid.set(child);
        return 'solved';
      }
      if (status === 'stuck') survivors.push(child);
    }
    if (survivors.length === 0) return 'contradiction';
    if (survivors.length === 1) {
      grid.set(survivors[0]!);
      return 'progress';
    }
    const changed: number[] = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const v = survivors[0]![i];
      let agree = true;
      for (let s = 1; s < survivors.length; s++) {
        if (survivors[s]![i] !== v) {
          agree = false;
          break;
        }
      }
      if (agree && v !== UNKNOWN) {
        grid[i] = v;
        changed.push(i);
      }
    }
    if (changed.length === 0) return { stuck: true, survivors };
    return 'progress';
  }

  /**
   * Cell probing, bounded: try unknown cells both ways, a pass at a time.
   * A value that contradicts is ruled out (the surviving trial's whole grid
   * is adopted — every cell it set is a forced consequence); cells both
   * trials agree on are forced; a trial that finishes the puzzle ends it.
   * 'solved' | 'contradiction' | 'progress' | 'stuck'. The work quota keeps
   * this from eating the search budget on the big puzzles.
   */
  private cellProbe(grid: Int8Array, quota: number): string {
    const stopAt = this.work + quota;
    const { width: W } = this.p;
    for (let pass = 0; pass < 3; pass++) {
      let changed = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work >= stopAt || this.spent) break;
        const dirty = this.dirtyFromChanges([cell]);
        const a = grid.slice();
        a[cell] = FILLED;
        const sa = this.propagate(a, dirty.r, dirty.c);
        if (sa === 'solved') {
          grid.set(a);
          return 'solved';
        }
        const b = grid.slice();
        b[cell] = EMPTY;
        const dirty2 = this.dirtyFromChanges([cell]);
        const sb = this.propagate(b, dirty2.r, dirty2.c);
        if (sb === 'solved') {
          grid.set(b);
          return 'solved';
        }
        if (this.spent) break;
        if (sa === 'contradiction' && sb === 'contradiction') return 'contradiction';
        if (sa === 'contradiction') {
          grid.set(b);
          changed = true;
        } else if (sb === 'contradiction') {
          grid.set(a);
          changed = true;
        } else {
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a[i] !== UNKNOWN && a[i] === b[i]) {
              grid[i] = a[i];
              changed = true;
            }
          }
        }
      }
      if (this.spent) return 'stuck';
      if (!changed) return 'stuck';
    }
    return 'progress';
  }

  /** Depth-first search from `grid` (changed in place by propagation). */
  private dfs(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array, depth = 0): Int8Array | null {
    for (;;) {
      const status = this.propagate(grid, rowDirty, colDirty);
      if (status === 'solved') return grid;
      if (status !== 'stuck' || this.spent) return null;
      const probe = this.probeBranch(grid);
      if (probe === 'solved') return grid;
      if (probe === 'contradiction' || this.spent) return null;
      if (probe === 'progress') {
        // Forced cells landed: propagate again from them.
        const { width: W, height: H } = this.p;
        rowDirty = new Uint8Array(H).fill(1);
        colDirty = new Uint8Array(W).fill(1);
        continue;
      }
      // Placement probing stalled (too wide, or survivors agree on nothing):
      // probe cells directly. This is the workhorse the kit's reference
      // uses at every node: one forced cell here can collapse the tree.
      // At the root the quota is generous; deeper, keep it small so the
      // budget still buys branching.
      const cp = this.cellProbe(grid, depth === 0 ? Math.max(8000, (this.limit / 8) | 0) : 2000);
      if (cp === 'solved') return grid;
      if (cp === 'contradiction' || this.spent) return null;
      if (cp === 'progress') {
        const { width: W, height: H } = this.p;
        rowDirty = new Uint8Array(H).fill(1);
        colDirty = new Uint8Array(W).fill(1);
        continue;
      }
      if (probe !== 'skip') {
        // Several placements survive and agree on nothing new: branch over
        // them; each survivor is already propagated to a fixed point.
        for (const survivor of (probe as { stuck: true; survivors: Int8Array[] }).survivors) {
          if (this.spent) return null;
          const r = this.dfs(survivor, new Uint8Array(this.p.height), new Uint8Array(this.p.width), depth + 1);
          if (r) return r;
        }
        return null;
      }
      // Line too wide to probe: guess one of its cells.
      const { width: W } = this.p;
      const line = this.pickBranchLine(grid);
      const cells = this.extractLine(grid, line.isRow, line.index);
      let cell = -1;
      for (let i = 0; i < cells.length; i++) {
        if (cells[i] === UNKNOWN) {
          cell = line.isRow ? line.index * W + i : i * W + line.index;
          break;
        }
      }
      for (const v of [FILLED, EMPTY]) {
        if (this.spent) return null;
        const child = grid.slice();
        child[cell] = v;
        const dirty = this.dirtyFromChanges([cell]);
        const r = this.dfs(child, dirty.r, dirty.c, depth + 1);
        if (r) return r;
      }
      return null;
    }
  }

  /** Solve the puzzle: a finished grid, or the best partial grid on budget-out. */
  solve(): Int8Array {
    const { width: W, height: H } = this.p;
    const grid = new Int8Array(W * H);
    const rowDirty = new Uint8Array(H).fill(1);
    const colDirty = new Uint8Array(W).fill(1);
    const solved = this.dfs(grid, rowDirty, colDirty);
    return solved ?? grid;
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function emptyText(p: Puzzle): string {
  return Array.from({ length: p.height }, () => '.'.repeat(p.width)).join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let pool = TOTAL_WORK;
for (const id of readdirSync(INPUT).sort()) {
  let puzzle: Puzzle | null = null;
  try {
    puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  } catch {
    puzzle = null;
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  if (!puzzle) continue;
  // Per-puzzle cap by size class, drawn from the shared pool.
  const side = Math.max(puzzle.width, puzzle.height);
  const cap = side <= 30 ? CAP_SMALL : side <= 50 ? CAP_MID : CAP_BIG;
  const limit = Math.min(cap, Math.max(5000, pool));
  let text: string;
  try {
    const solver = new PuzzleSolver(puzzle, limit);
    const grid = solver.solve();
    pool -= solver.workSpent;
    text = gridText(puzzle, grid);
  } catch {
    text = emptyText(puzzle);
  }
  writeFileSync(join(OUTPUT, id, 'solution.txt'), text);
}

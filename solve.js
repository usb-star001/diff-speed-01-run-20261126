// Fast drop-in for makefun-diff 1.0.0 (own implementation, written for this bounty).
//
// Same answer as makefun-diff 1.0.0 on every input, by the same rule:
// lines cut after every "\n"; common prefix then common suffix kept; between them
// Myers's greedy search keeping, on each diagonal, the path furthest into the old
// text, taking the deletion's path when deletion and insertion reach the same point,
// never moving past either text's end, pruning no edge diagonal, and following every
// run of equal lines as far as it goes; the first path to reach both ends is the
// script. The patch is then built exactly as makefun-diff builds it.
//
// Speed comes from: lines interned to integer ids (compares are int compares),
// the Myers search over Int32Array V-arrays with every round's array kept for an
// exact backtrack (no path objects, no allocation in the hot loop), a diagonal band
// that skips diagonals no shortest path of length at most DUB can use (with an
// unbanded retry if a case ever passes DUB), and the patch built from the ids with
// lazily materialised line strings. The search, the backtrack and the patch builder
// are separate functions, so the one-off work never shares a compilation unit with
// the hot loop.

const KEEP = 0;
const DELETE = 1;
const INSERT = 2;
/** V value for a diagonal no path reached. Below every real x (>= -1) and below -2. */
const SENTINEL = -1000000000;
/** The edit-distance band the search runs under; past it, it retries unbanded. */
const DUB = 4800;

/** Intern one text's lines to integer ids. id = (partId << 1) | hasNewline. */
function tokenizeIds(text, map, parts) {
  const sp = text.split('\n');
  const last = sp.length - 1;
  const hasLast = sp[last] !== '';
  const ids = new Int32Array(last + (hasLast ? 1 : 0));
  let w = 0;
  for (let i = 0; i < last; i++) {
    const part = sp[i];
    let pid = map.get(part);
    if (pid === undefined) {
      pid = parts.length;
      parts.push(part);
      map.set(part, pid);
    }
    ids[w++] = (pid << 1) | 1;
  }
  if (hasLast) {
    const part = sp[last];
    let pid = map.get(part);
    if (pid === undefined) {
      pid = parts.length;
      parts.push(part);
      map.set(part, pid);
    }
    ids[w++] = pid << 1;
  }
  return ids;
}

/**
 * The forward Myers search on a into b (both Int32Array of line ids).
 * Returns { Vs, D } where Vs[d] is the V-array after d edits (index k + d holds
 * the furthest old-line index reached on diagonal k, last line consumed, -1 for
 * none, SENTINEL when no path reached that diagonal) and D is the edit distance,
 * or null when the distance is past `dub`.
 *
 * At depth d only diagonals k with |km - k| <= dub - d are processed, since
 * reaching the end from such a diagonal needs at least |km - k| more edits, so a
 * diagonal outside that band cannot lie on a shortest path of length at most dub.
 * The reference's own shortest path stays inside the band whenever D <= dub, so
 * the path the backtrack replays is the same one the unpruned search finds.
 */
function myersForward(a, b, dub) {
  const N = a.length;
  const M = b.length;
  const Vs = [];
  // d = 0: the initial run of equal lines on diagonal 0.
  let x = -1;
  let y = -1;
  while (x + 1 < N && y + 1 < M && a[x + 1] === b[y + 1]) {
    x++;
    y++;
  }
  const V0 = new Int32Array(1);
  V0[0] = x;
  Vs.push(V0);
  if (x === N - 1 && y === M - 1) return { Vs, D: 0 };
  const n1 = N - 1;
  const m1 = M - 1;
  const km = N - M; // only diagonal km can reach both ends
  for (let d = 1; ; d++) {
    if (d > dub) return null;
    const Vp = Vs[d - 1];
    const Vc = new Int32Array(2 * d + 1);
    const itarget = d + km; // index of diagonal km in this round, when in range
    // The diagonals this round may use: |k| <= d and |km - k| <= dub - d.
    const rem = dub - d;
    let klo = -d;
    if (km - rem > klo) klo = km - rem;
    let khi = d;
    if (km + rem < khi) khi = km + rem;
    if (((klo - d) & 1) !== 0) klo++;
    if (((khi - d) & 1) !== 0) khi--;
    const ilo = klo + d;
    const ihi = khi + d;
    // k = i - d, i stepping ilo, ilo+2, ..., ihi. Diagonal k-1 of round d-1 sits
    // at index i-2, diagonal k+1 at index i; both out of range exactly at the
    // edges (i = 0 / i = 2d), and both inside the previous round's band otherwise.
    for (let i = ilo; i <= ihi; i += 2) {
      const Xprev = i >= 2 ? Vp[i - 2] : SENTINEL;
      const Xnext = i <= 2 * d - 2 ? Vp[i] : SENTINEL;
      // A deletion is a candidate only while an old line is left to delete, an
      // insertion only while a new line is left to insert.
      const delValid = Xprev !== SENTINEL && Xprev + 1 < N;
      const insValid = Xnext !== SENTINEL && Xnext - (i - d) < M;
      if (!delValid && !insValid) {
        Vc[i] = SENTINEL;
        continue;
      }
      // The deletion's path when both reach the same point (delX >= insX).
      const delX = delValid ? Xprev + 1 : -2;
      const insX = insValid ? Xnext : -2;
      let xx = delX >= insX ? delX : insX;
      let yy = xx - (i - d);
      // Follow every run of lines equal in both as far as it goes.
      while (xx + 1 < N && yy + 1 < M && a[xx + 1] === b[yy + 1]) {
        xx++;
        yy++;
      }
      Vc[i] = xx;
      if (i === itarget && xx === n1 && yy === m1) {
        Vs.push(Vc);
        return { Vs, D: d };
      }
    }
    Vs.push(Vc);
  }
}

/**
 * The edit runs of a into b, replaying the one path the forward search took:
 * [{ kind, count }] with kind 0 keep / 1 delete / 2 insert, consecutive runs of
 * one kind merged, as the reference's path components come out.
 */
function myersRuns(a, b, Vs, D) {
  const N = a.length;
  const M = b.length;
  const runs = [];
  const push = (kind, count) => {
    if (count <= 0) return;
    const last = runs[runs.length - 1];
    if (last !== undefined && last.kind === kind) last.count += count;
    else runs.push({ kind, count });
  };
  if (D === 0) {
    push(KEEP, Vs[0][0] + 1);
    return runs;
  }
  // Backtrack the one path the forward search took, from (D, N - M).
  const moveKind = new Int8Array(D + 1); // 1-based by d: DELETE or INSERT
  const snakeLen = new Int32Array(D + 1); // 1-based by d: kept lines after the move
  let cx = N - 1;
  let cy = M - 1;
  for (let d = D; d >= 1; d--) {
    const Vp = Vs[d - 1];
    const k = cx - cy;
    const i = k + d; // index of diagonal k in round d
    const Xprev = i >= 2 ? Vp[i - 2] : SENTINEL;
    const Xnext = i <= 2 * d - 2 ? Vp[i] : SENTINEL;
    const delValid = Xprev !== SENTINEL && Xprev + 1 < N;
    const insValid = Xnext !== SENTINEL && Xnext - k < M;
    const delX = delValid ? Xprev + 1 : -2;
    const insX = insValid ? Xnext : -2;
    let x0;
    let px;
    let py;
    if (delX >= insX) {
      // Deletion: one old line past the (d-1)-point on diagonal k-1.
      x0 = delX;
      px = Xprev;
      py = Xprev - (k - 1);
      moveKind[d] = DELETE;
    } else {
      // Insertion: one new line past the (d-1)-point on diagonal k+1.
      x0 = insX;
      px = Xnext;
      py = Xnext - (k + 1);
      moveKind[d] = INSERT;
    }
    snakeLen[d] = cx - x0;
    cx = px;
    cy = py;
  }
  push(KEEP, cx + 1);
  for (let d = 1; d <= D; d++) {
    push(moveKind[d], 1);
    push(KEEP, snakeLen[d]);
  }
  return runs;
}

/** The patch of the runs, exactly as makefun-diff builds it. */
function buildPatch(aIds, bIds, runs, lineOf) {
  const n = aIds.length;
  const m = bIds.length;
  // The change runs: each a stretch of deletions and insertions between two kept lines, at old line o and new line p.
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (const r of runs) {
    if (r.kind === KEEP) {
      o += r.count;
      p += r.count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (r.kind === DELETE) {
      c.dels += r.count;
      o += r.count;
      deleted += r.count;
    } else {
      c.ins += r.count;
      p += r.count;
      inserted += r.count;
    }
  }

  // The hunks: change runs at most 2 * 3 kept lines apart share one.
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }
  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = Math.max(0, first.o - 3);
    const newStart = first.p - (first.o - oldStart);
    const after = Math.min(3, n - (last.o + last.dels));
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) {
        const line = lineOf(aIds[at]);
        out.push('=', line);
        if (!line.endsWith('\n')) out.push('\n%\n');
      }
      for (let i = 0; i < c.dels; i++) {
        const line = lineOf(aIds[c.o + i]);
        out.push('-', line);
        if (!line.endsWith('\n')) out.push('\n%\n');
      }
      for (let i = 0; i < c.ins; i++) {
        const line = lineOf(bIds[c.p + i]);
        out.push('+', line);
        if (!line.endsWith('\n')) out.push('\n%\n');
      }
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) {
      const line = lineOf(aIds[at]);
      out.push('=', line);
      if (!line.endsWith('\n')) out.push('\n%\n');
    }
  }
  return out.join('');
}

/** makefun-diff 1.0.0's answer for one case's input. */
export function run(input) {
  const map = new Map();
  const parts = [];
  const aIds = tokenizeIds(input.old, map, parts);
  const bIds = tokenizeIds(input.new, map, parts);
  const n = aIds.length;
  const m = bIds.length;
  // The line string of an id, materialised once (repeated lines share it).
  const lineCache = new Array(parts.length * 2);
  const lineOf = (id) => {
    let s = lineCache[id];
    if (s === undefined) {
      s = parts[id >> 1] + ((id & 1) ? '\n' : '');
      lineCache[id] = s;
    }
    return s;
  };

  // The common prefix, then the common suffix of what is left.
  let prefix = 0;
  while (prefix < n && prefix < m && aIds[prefix] === bIds[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && aIds[n - 1 - suffix] === bIds[m - 1 - suffix]) suffix++;

  const runs = [];
  if (prefix > 0) runs.push({ kind: KEEP, count: prefix });
  // The search is banded by DUB (see myersForward): the cases this bounty draws
  // stay far below it (64 drawn cases peaked at 4,470 edits), and a case past it
  // is simply searched again without the band, so the answer never changes.
  let fwd = myersForward(aIds.subarray(prefix, n - suffix), bIds.subarray(prefix, m - suffix), DUB);
  if (fwd === null) fwd = myersForward(aIds.subarray(prefix, n - suffix), bIds.subarray(prefix, m - suffix), 1000000000);
  runs.push(...myersRuns(aIds.subarray(prefix, n - suffix), bIds.subarray(prefix, m - suffix), fwd.Vs, fwd.D));
  if (suffix > 0) runs.push({ kind: KEEP, count: suffix });

  return buildPatch(aIds, bIds, runs, lineOf);
}

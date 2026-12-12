import type { ParallelPair } from "./index.js";

export interface CoherenceOptions {
  /** Evenly spaced anchor rows. All input rows remain queryable. */
  maxAnchors?: number;
  /** Deterministic seed for the permutation control. */
  seed?: number;
}

export interface CoherenceResult {
  /** Positive favors current placement. Negative favors exchange for compare. */
  correlation: number | null;
  /** Two-sided shuffled-anchor tail area, not a probability of correctness. */
  shuffleP: number | null;
  anchorCount: number;
  /** Does the sign survive deleting any one anchor? */
  stable: boolean;
  status: "insufficient_data" | "uncertain" | "supported" | "review_swap";
  /** Largest signed contributions. Indices refer to the input pairs. */
  witnesses: { index: number; contribution: number }[];
}

function features(text: string) {
  const keys = new Set<string>();
  for (const word of text
    .normalize("NFC")
    .toLowerCase()
    .match(/[\p{L}\p{M}\p{N}]+/gu) ?? []) {
    keys.add(":" + word);
    const chars = Array.from(word);
    for (let j = 0; j + 3 <= chars.length; j++)
      keys.add(chars.slice(j, j + 3).join(""));
  }
  return keys;
}

// Separate, sparse within-language indices. No bilingual string comparison.
function index(texts: string[]) {
  const rows = texts.map(features);
  const postings = new Map<string, number[]>();
  rows.forEach((keys, i) => {
    for (const key of keys) {
      let ids = postings.get(key);
      if (!ids) postings.set(key, (ids = []));
      ids.push(i);
    }
  });
  const weight = (df: number) => Math.log((rows.length + 1) / (df + 1)) ** 2;
  const norm = rows.map((keys) => {
    let mass = 0;
    for (const k of keys) mass += weight(postings.get(k)!.length);
    return Math.sqrt(mass) || 1;
  });
  return (text: string, output: Float64Array, scale: number) => {
    const dots = new Float64Array(rows.length);
    let mass = 0;
    for (const key of features(text)) {
      const ids = postings.get(key);
      const w = weight(ids?.length ?? 0);
      mass += w;
      if (ids) for (const i of ids) dots[i] += w;
    }
    const factor = scale / (Math.sqrt(mass) || 1);
    for (let i = 0; i < rows.length; i++)
      output[i] += (factor * dots[i]) / norm[i];
  };
}

function centre(values: number[]) {
  if (!values.length) return null;
  const mean = values.reduce((sum, x) => sum + x, 0) / values.length;
  const norm = Math.sqrt(values.reduce((sum, x) => sum + (x - mean) ** 2, 0));
  return norm > 1e-12 ? values.map((x) => (x - mean) / norm) : null;
}

function evidence(
  indices: number[],
  sx: Float64Array,
  ty: Float64Array,
  seed: number,
  exchange: boolean,
): CoherenceResult {
  const n = indices.length;
  const x = centre(Array.from(sx)),
    y = centre(Array.from(ty));
  if (!x || !y || n < 8)
    return {
      correlation: null,
      shuffleP: null,
      stable: false,
      anchorCount: n,
      status: "insufficient_data",
      witnesses: [],
    };
  const contributions = x.map((v, i) => v * y[i]);
  const correlation = Math.max(
    -1,
    Math.min(
      1,
      contributions.reduce((s, v) => s + v, 0),
    ),
  );
  // Re-centering after removing one row changes the covariance numerator
  // by exactly n/(n-1) times that row's centered product.
  const stable = contributions.every(
    (v) => (correlation - (v * n) / (n - 1)) * Math.sign(correlation) > 1e-10,
  );
  let hits = 0;
  const permuted = y.slice();
  for (let rep = 0; rep < 199; rep++) {
    for (let i = n - 1; i > 0; i--) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const j = Math.floor(((i + 1) * seed) / 4294967296);
      [permuted[i], permuted[j]] = [permuted[j], permuted[i]];
    }
    let s = 0;
    for (let i = 0; i < n; i++) s += x[i] * permuted[i];
    if (Math.abs(s) >= Math.abs(correlation) - 1e-12) hits++;
  }
  const shuffleP = (hits + 1) / 200;
  const status =
    !stable || shuffleP > 0.05
      ? "uncertain"
      : correlation > 0
        ? "supported"
        : exchange
          ? "review_swap"
          : "uncertain";
  const witnesses = contributions
    .map((v, j) => ({ index: indices[j], contribution: v }))
    .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
    .slice(0, 5);
  return { anchorCount: n, correlation, shuffleP, stable, status, witnesses };
}

/** Audit approximately aligned drafts without checked translations or WASM.
 * Blocks are contiguous, have equal width and must not overlap. */
export function createCoherenceProfile(
  pairs: readonly ParallelPair[],
  options: CoherenceOptions = {},
) {
  const cap = options.maxAnchors ?? 512;
  if (!Number.isSafeInteger(cap) || cap < 8)
    throw new RangeError("maxAnchors must be an integer >= 8");
  const input = pairs.map(({ source, target }) => ({ source, target }));
  const valid = (p: ParallelPair) =>
    /[\p{L}\p{N}]/u.test(p.source) && /[\p{L}\p{N}]/u.test(p.target);
  const all = input.flatMap((p, i) => (valid(p) ? [i] : []));
  const ids =
    all.length <= cap
      ? all
      : Array.from(
          { length: cap },
          (_, k) => all[Math.floor((k * all.length) / cap)],
        );
  const source = index(ids.map((i) => input[i].source)),
    target = index(ids.map((i) => input[i].target));
  const seed = options.seed ?? 42;
  function range(start: number, width: number) {
    if (
      !Number.isSafeInteger(start) ||
      !Number.isSafeInteger(width) ||
      start < 0 ||
      width < 1 ||
      start + width > input.length
    )
      throw new RangeError("Invalid block bounds");
    return input.slice(start, start + width);
  }

  function run(
    a: ParallelPair[],
    b: ParallelPair[],
    exclude: (i: number) => boolean,
  ) {
    const sx = new Float64Array(ids.length),
      ty = new Float64Array(ids.length);
    const use: number[] = [];
    if ([...a, ...b].every(valid)) {
      ids.forEach((i, j) => {
        if (!exclude(i)) use.push(j);
      });
      for (const [block, scale] of [
        [a, 1],
        [b, -1],
      ] as const)
        for (const p of block) {
          source(p.source, sx, scale / block.length);
          target(p.target, ty, scale / block.length);
        }
    }
    return evidence(
      use.map((j) => ids[j]),
      Float64Array.from(use, (j) => sx[j]),
      Float64Array.from(use, (j) => ty[j]),
      seed,
      b.length > 0,
    );
  }
  return {
    /** Compare a new draft against the frozen anchors. For indexed rows use check. */
    assess(pair: ParallelPair) {
      return run([pair], [], () => false);
    },
    /** Check one row or passage, excluding the whole passage from the votes. */
    check(start: number, width = 1) {
      return run(
        range(start, width),
        [],
        (i) => i >= start && i < start + width,
      );
    },
    /** Compare the given assignment with the exchanged assignment. */
    compare(a: number, b: number, width = 1) {
      const left = range(a, width),
        right = range(b, width);
      if (Math.abs(a - b) < width)
        throw new RangeError("Blocks must not overlap");
      return run(
        left,
        right,
        (i) => (i >= a && i < a + width) || (i >= b && i < b + width),
      );
    },
  };
}

/** Difference of assignments for two inputs, using four FastIso totals. */
export function pairingMargin(
  aa: number,
  ab: number,
  ba: number,
  bb: number,
): number {
  return aa - ab + (bb - ba);
}

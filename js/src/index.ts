import { initWasm, type WasmInitInput } from "./wasm-loader.js";
import type { WasmFastIso } from "./wasm/fast_iso_wasm.js";

export { initWasm, type WasmInitInput };
export {
  createCoherenceProfile,
  pairingMargin,
  type CoherenceOptions,
  type CoherenceResult,
} from "./coherence.js";

/** Current default engine version resolved by `"latest"`. */
export const LATEST_VERSION = "2.3.0" as const;

/** All version selectors accepted by `createScorer` and `deserializeScorer`. */
export const SUPPORTED_VERSIONS = [
  "latest",
  "1.2",
  "1.2.0",
  "2.0",
  "2.0.0",
  "2.1",
  "2.1.0",
  "2.2",
  "2.2.0",
  "2.3",
  "2.3.0",
] as const;

export type VersionSelector = (typeof SUPPORTED_VERSIONS)[number] | (string & {});

export interface ParallelPair {
  source: string;
  target: string;
}

export interface FitOptions {
  /** Engine version to use. Defaults to `"latest"` (`"2.1.0"`). Pin e.g. `"1.2"` or `"2.0"` for reproducible evals. */
  version?: VersionSelector;
  /** Run out-of-fold per-project calibration and 5-feature Ridge source-difficulty residualizer. Default: `true`. */
  fitCal?: boolean;
  /** Max held-out rows used for OOF calibration. Default: `120`. */
  maxCal?: number;
  /** Max rows kept in the TF-IDF echo & LM index (sweet spot: `1000`, `< 1.6 ms/cand`). Set `null` to disable cap. */
  indexCap?: number | null;
  /** Max corpus pairs used for full-corpus subword/stem IBM1 alignment. Default: `12000`. */
  maxLexicalPairs?: number;
}

export interface DeserializeOptions {
  /** Expected engine version. Defaults to `"latest"`. */
  version?: VersionSelector;
  /**
   * If `false` (default), returns `null` when a cached blob was built by a different engine version
   * so callers can cleanly rebuild in a background worker.
   * If `true`, throws on version mismatch.
   */
  strict?: boolean;
}

export interface ScoreBreakdown {
  engineVersion: string;
  total: number;
  residual: number;
  isoProfile: number;
  bidiEcho: number;
  lexicalCons: number;
  entityGuard: number;
  halfOrder: number;
  infoMass: number;
  fluencyFloor: number;
  clonePenalty: number;
  repPenalty: number;
  sourceMaxIdf: number;
  diagnostics: string[];
  /** Localized conformal p-value in `(0, 1]` (v2.0+ only). Lower = more anomalous. */
  conformalP?: number;
  /** Per-lens guide-star standardized z-scores `[geo, subIbm, uotMass, uotOrder, parity, dualAlien, surface, infoFlu, triang, zipfSkip, bleuRank]` (v2.0+ only, `bleuRank` added in v2.3.0). */
  lensZ?: number[];
}

export interface PickBestOptions {
  /** Weight on FastIso z-score vs. MBR consensus z-score (0..1). Default: `0.45`. */
  isoWeight?: number;
  /** Enable multi-draft CPU lattice span stitching. Default: `false`. */
  stitch?: boolean;
  /** Enable zero-LLM-call monotonic CPU glossary swap for Doppler-foreign tokens. Default: `true`. */
  glossarySwap?: boolean;
  /** Max greedy CPU edits when `stitch` or `glossarySwap` is enabled. Default: `3`. */
  maxEdits?: number;
  /** Minimum donor draft support for lattice span proposals. Default: `2`. */
  minSupport?: number;
}

export interface CandidateRank {
  index: number;
  text: string;
  combinedScore: number;
  mbrScore: number;
  breakdown: ScoreBreakdown;
}

export interface PickBestResult {
  engineVersion: string;
  bestText: string;
  bestIndex: number;
  editsApplied: number;
  finalBreakdown: ScoreBreakdown;
  ranked: CandidateRank[];
}

export interface GlossaryOptions {
  maxTerms?: number;
  minDf?: number;
  minProb?: number;
  passageLocks?: Record<string, string>;
}

export interface GlossaryTarget {
  term: string;
  prob: number;
}

export interface GlossaryHint {
  sourceTerm: string;
  targets: GlossaryTarget[];
  idf: number;
  locked: boolean;
}

export interface TokenFlag {
  tokenIndex: number;
  token: string;
  score: number;
  /** Optional human-readable anomaly reason (v2.0+ trust-calibrated localization). */
  reason?: string;
}

export interface MissingTerm {
  sourceTerm: string;
  expectedTarget: string;
}

export interface SpanAnomalyReport {
  engineVersion: string;
  baseScore: number;
  worstSpanIdx: [number, number] | null;
  worstSpanText: string;
  worstSpanGain: number;
  maskedTemplate: string;
  /** Safe Doppler-only mask template (only masks verified foreign tokens, never rare OOV nouns). */
  safeMaskedTemplate: string | null;
  missingTerms: MissingTerm[];
  foreignTokens: TokenFlag[];
  seamSpikes: TokenFlag[];
}

export interface TermSplit {
  sourceWord: string;
  dominantTarget: string;
  formCounts: Record<string, number>;
  verseIndices: number[];
  missingIndices: number[];
}

export interface SeamGap {
  leftIndex: number;
  rightIndex: number;
  gap: number;
}

export interface PassageDriftReport {
  engineVersion: string;
  meanVerseIso: number;
  meanWin3Iso: number;
  transitionIso: number;
  termConsistencyRate: number;
  termSplits: TermSplit[];
  flaggedVerses: number[];
  verseIsoScores: number[];
  worstSeams: SeamGap[];
  /** Multi-scale `W=1` + `W=3` context-shunted verse scores (v2.0+). */
  shuntedVerseScores?: number[];
  /** Adjacent-neighbor target bleed excess `max(0, sim_T(i, i±1) - sim_S(i, i±1))` (v2.0+). */
  contextBleedScores?: number[];
  /** Local sliding-window (±2) relational matrix divergence `mean |sim_T(i,j) - sim_S(i,j)|` (v2.0+). */
  localMatrixDivergence?: number[];
  /** Sliding-window (±5) local-vs-global in-language Zipfian burstiness divergence (v2.0+). */
  burstinessDivergence?: number[];
  /** Verse indices where isolated `W=1` looks anomalous yet `W=3` snaps back to normal (likely harmless boundary shift). */
  boundaryShiftIndices?: number[];
  /** Calibrated Heaps' law vocabulary-growth slope discrepancy `|z_res(beta_S, beta_T)|` (v2.3.0+). */
  heapsBetaDelta?: number;
  heapsBetaSource?: number;
  heapsBetaTarget?: number;
  /** Calibrated lag-1..3 adjacent char-3gram autocorrelation curve discrepancy (v2.3.0+). */
  lagAutocorrDelta?: number;
  lagAutocorrSource?: number[];
  lagAutocorrTarget?: number[];
  /** Centered 5-verse rolling dual-side total-surprisal drift `|mean(z_info)|` per verse (v2.3.0+). */
  rollingInfoDrift?: number[];
  /** Centered 5-verse rolling dual-side per-token entropy drift `|mean(z_ent)|` per verse (v2.3.0+). */
  rollingEntropyDrift?: number[];
  /** Combined calibrated dual-side macro passage drift anomaly score (higher = stronger structural/flattening drift, v2.3.0+). */
  macroDriftScore?: number;
}

function mapBreakdown(raw: any): ScoreBreakdown {
  return {
    engineVersion: raw.engine_version,
    total: raw.total,
    residual: raw.residual,
    isoProfile: raw.iso_profile,
    bidiEcho: raw.bidi_echo,
    lexicalCons: raw.lexical_cons,
    entityGuard: raw.entity_guard,
    halfOrder: raw.half_order,
    infoMass: raw.info_mass,
    fluencyFloor: raw.fluency_floor,
    clonePenalty: raw.clone_penalty,
    repPenalty: raw.rep_penalty,
    sourceMaxIdf: raw.source_max_idf,
    diagnostics: raw.diagnostics ?? [],
    ...(raw.conformal_p !== undefined ? { conformalP: raw.conformal_p } : {}),
    ...(raw.lens_z !== undefined ? { lensZ: Array.from(raw.lens_z) } : {}),
  };
}

function mapToRecord(val: unknown): Record<string, number> {
  if (val instanceof Map) {
    const out: Record<string, number> = {};
    for (const [k, v] of val.entries()) out[String(k)] = Number(v);
    return out;
  }
  return (val as Record<string, number>) ?? {};
}

export class FastIsoScorer {
  #inner: WasmFastIso | null;

  /** @internal */
  constructor(inner: WasmFastIso) {
    this.#inner = inner;
  }

  #get(): WasmFastIso {
    if (!this.#inner) {
      throw new Error("FastIsoScorer has been disposed");
    }
    return this.#inner;
  }

  /** Concrete semantic version of the engine backing this scorer (e.g. `"1.2.0"`). */
  get engineVersion(): string {
    return this.#get().engineVersion;
  }

  /** Number of rows indexed in the TF-IDF / LM index (capped by `indexCap`). */
  get corpusSize(): number {
    return this.#get().corpusSize;
  }

  /** Number of full-corpus rows available to the subword/stem IBM1 aligner. */
  get lexicalSize(): number {
    return this.#get().lexicalSize;
  }

  /** Score a single `(source, candidate)` pair. */
  score(source: string, candidate: string): ScoreBreakdown {
    return this.scoreBatch(source, [candidate])[0];
  }

  /** Score a batch of candidate translations against one source string (~1 ms/candidate). */
  scoreBatch(source: string, candidates: string[]): ScoreBreakdown[] {
    const raw = this.#get().scoreBatch(source, candidates) as any[];
    return raw.map(mapBreakdown);
  }

  /**
   * Pick the best candidate from a pool using Soft `FastIso + MBR` consensus,
   * with optional monotonic CPU glossary swaps and multi-draft lattice stitching.
   */
  pickBest(
    source: string,
    candidates: string[],
    options: PickBestOptions = {},
  ): PickBestResult {
    const raw = this.#get().pickBest(source, candidates, options) as any;
    return {
      engineVersion: raw.engine_version,
      bestText: raw.best_text,
      bestIndex: raw.best_index,
      editsApplied: raw.edits_applied,
      finalBreakdown: mapBreakdown(raw.final_breakdown),
      ranked: (raw.ranked ?? []).map((r: any) => ({
        index: r.index,
        text: r.text,
        combinedScore: r.combined_score,
        mbrScore: r.mbr_score,
        breakdown: mapBreakdown(r.breakdown),
      })),
    };
  }

  /** Extract high-confidence project glossary hints for content words in `source`. */
  extractGlossary(
    source: string,
    options: GlossaryOptions = {},
  ): GlossaryHint[] {
    const raw = this.#get().extractGlossary(source, options) as any[];
    return raw.map((h) => ({
      sourceTerm: h.source_term,
      targets: (h.targets ?? []).map((t: any) => ({
        term: t.term,
        prob: t.prob,
      })),
      idf: h.idf,
      locked: Boolean(h.locked),
    }));
  }

  /** Localize anomalous 1–2 token spans, Doppler-foreign words, and missing project terms. */
  localizeSpans(
    source: string,
    candidate: string,
    maxWindow = 2,
  ): SpanAnomalyReport {
    const raw = this.#get().localizeSpans(source, candidate, maxWindow) as any;
    return {
      engineVersion: raw.engine_version,
      baseScore: raw.base_score,
      worstSpanIdx: raw.worst_span_idx ?? null,
      worstSpanText: raw.worst_span_text,
      worstSpanGain: raw.worst_span_gain,
      maskedTemplate: raw.masked_template,
      safeMaskedTemplate: raw.safe_masked_template ?? null,
      missingTerms: (raw.missing_terms ?? []).map((m: any) => ({
        sourceTerm: m.source_term,
        expectedTarget: m.expected_target,
      })),
      foreignTokens: (raw.foreign_tokens ?? []).map((f: any) => ({
        tokenIndex: f.token_index,
        token: f.token,
        score: f.score,
        ...(typeof f.reason === "string" ? { reason: f.reason } : {}),
      })),
      seamSpikes: (raw.seam_spikes ?? []).map((s: any) => ({
        tokenIndex: s.token_index,
        token: s.token,
        score: s.score,
        ...(typeof s.reason === "string" ? { reason: s.reason } : {}),
      })),
    };
  }

  /** Audit macro passage-level coherence: 3-verse windows, transition isomorphism, and term splits. */
  scanPassageDrift(sources: string[], targets: string[]): PassageDriftReport {
    const raw = this.#get().scanPassageDrift(sources, targets) as any;
    return {
      engineVersion: raw.engine_version,
      meanVerseIso: raw.mean_verse_iso,
      meanWin3Iso: raw.mean_win3_iso,
      transitionIso: raw.transition_iso,
      termConsistencyRate: raw.term_consistency_rate,
      termSplits: (raw.term_splits ?? []).map((ts: any) => ({
        sourceWord: ts.source_word,
        dominantTarget: ts.dominant_target,
        formCounts: mapToRecord(ts.form_counts),
        verseIndices: ts.verse_indices ?? [],
        missingIndices: ts.missing_indices ?? [],
      })),
      flaggedVerses: raw.flagged_verses ?? [],
      verseIsoScores: raw.verse_iso_scores ?? [],
      worstSeams: (raw.worst_seams ?? []).map((s: any) => ({
        leftIndex: s.left_index,
        rightIndex: s.right_index,
        gap: s.gap,
      })),
      ...(Array.isArray(raw.shunted_verse_scores) ? { shuntedVerseScores: raw.shunted_verse_scores } : {}),
      ...(Array.isArray(raw.context_bleed_scores) ? { contextBleedScores: raw.context_bleed_scores } : {}),
      ...(Array.isArray(raw.local_matrix_divergence) ? { localMatrixDivergence: raw.local_matrix_divergence } : {}),
      ...(Array.isArray(raw.burstiness_divergence) ? { burstinessDivergence: raw.burstiness_divergence } : {}),
      ...(Array.isArray(raw.boundary_shift_indices) ? { boundaryShiftIndices: raw.boundary_shift_indices } : {}),
      ...(typeof raw.heaps_beta_delta === "number" ? { heapsBetaDelta: raw.heaps_beta_delta } : {}),
      ...(typeof raw.heaps_beta_source === "number" ? { heapsBetaSource: raw.heaps_beta_source } : {}),
      ...(typeof raw.heaps_beta_target === "number" ? { heapsBetaTarget: raw.heaps_beta_target } : {}),
      ...(typeof raw.lag_autocorr_delta === "number" ? { lagAutocorrDelta: raw.lag_autocorr_delta } : {}),
      ...(Array.isArray(raw.lag_autocorr_source) ? { lagAutocorrSource: raw.lag_autocorr_source } : {}),
      ...(Array.isArray(raw.lag_autocorr_target) ? { lagAutocorrTarget: raw.lag_autocorr_target } : {}),
      ...(Array.isArray(raw.rolling_info_drift) ? { rollingInfoDrift: raw.rolling_info_drift } : {}),
      ...(Array.isArray(raw.rolling_entropy_drift) ? { rollingEntropyDrift: raw.rolling_entropy_drift } : {}),
      ...(typeof raw.macro_drift_score === "number" ? { macroDriftScore: raw.macro_drift_score } : {}),
    };
  }

  /** Serialize the compiled scorer into a compact version-stamped binary blob for IndexedDB/disk caching. */
  serialize(): Uint8Array {
    return this.#get().serialize();
  }

  /** Free the underlying WebAssembly memory immediately. */
  dispose(): void {
    if (this.#inner) {
      this.#inner.free();
      this.#inner = null;
    }
  }
}

/**
 * Fit a new `FastIsoScorer` from validated parallel project pairs.
 * Defaults to `version: "latest"` (`2.1.0`).
 */
export async function createScorer(
  pairs: ParallelPair[],
  options: FitOptions = {},
): Promise<FastIsoScorer> {
  const mod = await initWasm();
  const wasmOpts = {
    version: options.version ?? "latest",
    fitCal: options.fitCal,
    maxCal: options.maxCal,
    indexCap: options.indexCap === null ? undefined : options.indexCap,
    disableIndexCap: options.indexCap === null,
    maxLexicalPairs: options.maxLexicalPairs,
  };
  const inner = new mod.WasmFastIso(pairs, wasmOpts);
  return new FastIsoScorer(inner);
}

/**
 * Restore a cached `FastIsoScorer` from `serialize()` bytes.
 * Returns `null` (unless `strict: true`) if the blob was built with an older/different engine version.
 */
export async function deserializeScorer(
  bytes: Uint8Array,
  options: DeserializeOptions = {},
): Promise<FastIsoScorer | null> {
  const mod = await initWasm();
  const version = options.version ?? "latest";
  try {
    const inner = mod.WasmFastIso.deserialize(bytes, version);
    return new FastIsoScorer(inner);
  } catch (err) {
    const msg = String(err);
    if (
      !options.strict &&
      (msg.includes("version mismatch") || msg.includes("unsupported binary format version"))
    ) {
      return null;
    }
    throw err;
  }
}

/** Read the engine version stamped in a serialized blob without decoding the index. */
export async function peekSerializedVersion(
  bytes: Uint8Array,
): Promise<string> {
  const mod = await initWasm();
  return mod.peekSerializedVersion(bytes);
}

/** Pure-WASM sentence-level `chrF++` (char 1–6 + word 1–2, beta=2.0), returning 0..100. */
export async function chrfPP(
  hypothesis: string,
  reference: string,
): Promise<number> {
  const mod = await initWasm();
  return mod.chrfPP(hypothesis, reference);
}

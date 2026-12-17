# Changelog

All notable changes to `@frontierrnd/translation-consistency` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.3.0] - 2026-12-16

### Added

- **11th zero-training lens `LENS_BLEU_RANK` (`bleu_smooth | S | Spearman`, exposed at `lensZ[10]`):** Strictly in-language smoothed BLEU-1..4 triangulation in `crates/fast-iso-core/src/bleu.rs` (`BleuAnchorBank`) and `scorer_v12.rs` (`select_s_anchors`). Profiles the source against 14 top TF-IDF source neighbors + 8 contrast anchors and compares that array via tie-averaged Spearman rank correlation against the candidate profiled against the matching target anchors, with leak-free OOF calibration in `GuideStarCalibrator`.
- **Dual-side passage macro trends on `PassageDriftReport` (`FastIsoV20::scanPassageDrift`):** Added `PassageMacroCal` (`crates/fast-iso-core/src/profile.rs`) and 9 optional fields on `PassageDriftReport` (`heapsBetaDelta`, `heapsBetaSource`, `heapsBetaTarget`, `lagAutocorrDelta`, `lagAutocorrSource`, `lagAutocorrTarget`, `rollingInfoDrift`, `rollingEntropyDrift`, `macroDriftScore`) measuring Heaps' law vocabulary growth slope (`beta`), lag-1..3 autocorrelation curve deltas, and 5-verse rolling residualized information/entropy drift.

### Changed

- **Engine version & binary cache format:** Promoted `LATEST_VERSION` / `ENGINE_VERSION_V20` to `"2.3.0"` (`"2.0"`–`"2.3"`, `"2.0.0"`–`"2.3.0"`, and `"latest"` all resolve to `"2.3.0"`). Bumped `BINARY_FORMAT_VERSION` from `2` to `3` so cached `v2.1.0`/`v2.2.0` binary blobs return `null` from `deserializeScorer` cleanly for rebuild.

### Verified Benchmarks (Compiled `v2.3.0` WASM, ~285 KB gzipped)

- **Aquilla Live Production Holdout (24 projects, `bench_wasm_v20.mjs`):**
  - Rotated 3-Fold Balanced (`n=20`): `RawAUC 0.6746`, `LenAUC 0.6463`, `HeavyAUC 0.6900`; Cold-Start (`n=5`): `RawAUC 0.6302`, `HeavyAUC 0.6555`; WASM throughput `0.997 ms/cand`.
  - Temporal Causal Balanced (`n=17`): `RawAUC 0.6484`, `LenAUC 0.6259`, `HeavyAUC 0.6816`; WASM throughput `0.840 ms/cand`.
- **8-Attack Goodhart Defense (`n=250`):** `Greek -> ULB Literal` `94.0%` (`arg_role_swap` `90.0%`), `Greek -> T4T Dynamic` `87.5%` (`arg_role_swap` `86.8%`).
- **Multi-Draft Best-of-8 (`n=250`):** `Pure FastIso = 52.21` (`43.2%` headroom), `Iso+MBR = 52.94` (`50.2%` headroom).
- **Span-Localization Trust (`bench_span_trust.mjs`):** `Sermon (grc->en)` `CleanFPR 0.0%`, `Cascade 0.0%`, `PairAUC 89.5%`; `Anglish (grc->ang)` `CleanFPR 0.0%` (down from `10.0%`), `Cascade 0.0%`, `PairAUC 77.3%`; 8-Typology Macro `CleanFPR 13.1%`, `Cascade 2.5%`.
- **Passage Macro Drift (`verify_v23_wasm_passage.mjs`, 7 typologies x 20 x 25v):** `mid_trunc30` Legacy `0.7807` -> WasmMacro `0.8539` / Fused `0.8661`; `ai_flattening` Legacy `0.9704` -> Fused `0.9900`; `context_bleed` Legacy `0.8489` -> Fused `0.8907`; `boundary_shift` `0.5607`. Real AI Bible chapters (15 Bibles / 120 ch): Shunted AI vs Human AUROC `0.9494`, Spearman `rho` vs `chrF++` `0.7441`.

## [2.2.0] - 2026-12-11

### Added

- `createCoherenceProfile` — Check draft coherence at verse and passage scales, inspect supporting rows and compare two assignments with or without checked pairs. The WASM engine stays at 2.1.0.

## [2.1.0] - 2026-12-03

### Added
- **Universal Script-Blind Morphology Views (`word_morph_views_universal`) & Bidirectional Subword UOT Alignment**:
  - Covers analytic, fusional (3–4 char inflected stems such as Greek `θεός`/`θεοῦ`/`θεόν`, Russian `бог`/`бога`), Semitic/Bantu prefixing (`s3:`/`s4:` for Hebrew `וַיֹּאמֶר`/`אָמַר`, Swahili/Vidunda `alisema`/`watasema`), agglutinative suffixing, and circumfixed/polysynthetic interior roots (`m3:`/`m4:`), with automatic high-frequency affix filtering (`df / n <= 0.35`) and pre-resolved integer ID lookups for zero-hash-overhead `score_pair`.
  - Extends `extractGlossary` with cold-start UOT + universal morphological stem fallback so inflected source forms still surface project terminology.
- **Trust-Calibrated, Zero-Cascade Sub-Span Localization (`FastIsoV20::localize_spans`)**:
  - Optional human-readable `reason` field on `TokenFlag` (`"foreign script character"`, `"untranslated source word"`, `"number mismatch with source"`, `"likely typo (near '...')"`, `"unsupported term for this source"`, `"repeated phrase"`, `"unusual word sequence"`, `"unusual spelling for this script"`).
  - Exact token-level localization of deterministic surface defects: cross-script leaks (via zero-dependency Unicode script family detection, never false-firing on rare native letters), untranslated source-word bleed, Unicode digit mismatches, adjacent-character interior transpositions, and 3-gram repetition loops.
  - Strict interior-edit typo guard (`len >= 6` or interior transposition `len >= 5`, first & last char match, corpus-scaled neighbor DF floor) preventing false positives on 4-letter minimal pairs (`near`/`fear`, `than`/`that`, `kumi`/`kuli`) and Bantu/Semitic/fusional prefix/suffix inflections (`gawele`/`yawele`, `jali`/`wali`).
  - Strictly **out-of-fold** calibration of `wlm_seam` and OOV per-token `FastChar4LM` BPC baselines (eliminating sentence-internal `seam_z` spikes on novel words like `"Shelters"` or Anglish `"errandgast"`).
  - Tail-gated, rare-concept-protected LOSO `worstSpan` scored with honest `FastIsoV20` `Δresidual` (eliminating false positives and deletion cascades on clean translations).

### Changed
- **`LATEST_VERSION` promoted from `"2.0.0"` to `"2.1.0"`** (`"2.0"` and `"2.0.0"` remain supported aliases resolving to `2.1.0`; `BINARY_FORMAT_VERSION` bumped to `2` so cached `2.0.0` blobs cleanly rebuild with the new OOF seam/BPC and subword tables).
- Filtered stale `v1.2` raw-fluency diagnostics on healthy `v2.1` cells (`p = 1.0`) and gated UOT null-sink diagnostics to Zipfian content words.

### Verified Benchmarks (`2.0.0` → `2.1.0`, Compiled WASM)
- **12-Typology Span-Trust Suite** (`Sermon grc→en`, `Anglish grc→ang`, `Hebrew hbo→en`, `Greek→T4T`, plus `gold-corruption-v3` `ukr/hin/ckb/aii/qve/esk/tgl/vid`):
  - `Sermon Translations` (`N=66` John 6): Clean FPR **`100.0% → 0.0%`**, Deletion Cascade **`100.0% → 0.0%`**, Defect Precision **`68.4% → 100.0%`** (`src_bleed 10/10`, `typo 8/8`, `bad_number 10/10`), PairAUC **`84.2% → 89.5%`**.
  - `Anglish Bible` (`N=64`): Clean FPR **`100.0% → 10.0%`**, Cascade **`95.0% → 0.0%`**, Defect Precision **`57.6% → 93.8%`**.
  - 8-Typology Macro Avg (`ukr, hin, ckb, aii, qve, esk, tgl, vid` at `N=60`): Clean FPR **`66.9% → 15.0%`**, Cascade **`46.9% → 2.5%`**, Precision **`44.0% → 59.2%`**.
- **Zero Cell-Level Regression:** 8-Attack Goodhart Defense ULB **`94.0%`**, T4T **`87.3%`**; Multi-Draft Best-of-8 `Iso+MBR` improved **`52.84 → 52.93`** (`50.1%` of Oracle-8 headroom); `0.18 ms/cand` compiled WASM.

## [2.0.0] - 2026-12-03

### Added
- **`FastIso v2.0` Multi-Lens Consistency & Anomaly Engine** (zero pretrained weights, zero ML training, script-blind, `< 0.6 ms/cand` compiled WASM, `~248 KB` gzipped `.wasm`), now resolved by default via `version: "latest"` (`"2.0.0"`):
  - **Unbalanced Sinkhorn Optimal Transport (`UOTMass`, `UOTOrder`)**: Bidirectional Dirichlet-smoothed diagonal FastAlign (flat-array EM) + 10-iteration Entropic Unbalanced Sinkhorn OT with proportional token striding on long paraphrases (`> 60` tokens), null-sink omission/insertion localization, and continuous order-inversion detection.
  - **Greedy Allosteric Parity Switches (`Parity`)**: Unsupervised discovery of polarity/quantifier allomorph pole pairs via greedy set-level $\phi$-maximization (e.g., negation and quantifier switches) that self-adapts to literal vs dynamic translation styles.
  - **Morphology-Safe Surface, Bleed, Alphabet & Delimiter Integrity (`Surface`)**: SymSpell 1-delete typo index with affix-edit guard (`is_affix_only_edit`), Unicode digit conservation, adaptive punctuation/quote polarity, untranslated source-language word bleed detection, unseen target-alphabet/script-leak guard, and unmatched delimiter / missing terminal-punctuation detection.
  - **Dual-Neighborhood Fluent Hallucination Contrast (`DualAlien`)**: Flags target words fluent in the global corpus but alien to the source's k-NN neighborhood.
  - **Rare-Word-Protected Info-Fluency (`InfoFlu`)**: Softens `fluency_floor` when `source_max_idf >= 5.2` so omitting rare source concepts no longer improves fluency.
  - **3-Bearing Indirect Triangulation (`Triang`)**: Reuses existing TF-IDF similarity vectors for subword-safe reverse back-projection (`T_top5 → S_top5 → covers x`), forward projection (`S_top5 → T_top5 → covers y`), and hubness-free symmetric reciprocal-rank echolocation (`RREcho`).
  - **Strictly In-Language Zipfian Rank Topography & Skip-Gram C-Scores (`ZipfSkip`)**: Independently profiles source vs target Zipfian tail ranks (`p90`) and Bayesian-shrunk `d=1` / `d=2..3` skip-gram C-scores calibrated via project-internal expectations.
- **Cold-Start-Safe 5D Guide-Star Localized Conformal Calibrator**:
  - Calibrates all 10 lenses locally against Gaussian-weighted out-of-fold guide stars in 5D source-difficulty space (active down to `n = 16`, removing the `v1.2` `< 80`-pair cold-start cliff).
  - Emits calibrated `conformalP` (`(0, 1]`) and 10-element `lensZ` on `ScoreBreakdown`.
  - Soft-saturates one-sided sparse structural alarms (`UOTOrder`, `Parity`, `DualAlien`, `Surface`) while anchoring within-verse `total` additively on `v1.2`'s continuous ranking backbone.
- **Multi-Scale Passage Context Shunting in `scanPassageDrift`**:
  - Added optional fields on `PassageDriftReport`: `shuntedVerseScores` (`W=1` + `W=3`), `contextBleedScores` (adjacent-neighbor target bleed excess), `localMatrixDivergence` (±2 local `M^S vs M^T` relational divergence), `burstinessDivergence` (±5 sliding-window in-language Zipfian burstiness mismatch), and `boundaryShiftIndices` (disentangling harmless verse-boundary shifts from genuine omissions).

### Changed
- **`LATEST_VERSION` promoted from `"1.2.0"` to `"2.0.0"`**:
  - Callers omitting `version` or passing `version: "latest"` now run `FastIso v2.0`.
  - Cached binary blobs serialized with `v1.2.0` will cleanly return `null` from `deserializeScorer(blob, { version: "latest" })` so workers trigger a fresh `v2.0` rebuild.
  - Pin `{ version: "1.2" }` to continue using `FastIso v1.2` with bit-identical Python golden parity (`fixtures/golden_v12.json`).
- Upgraded `localizeSpans` and `pickBest` under `v2.0` to surface UOT null-sink omissions/insertions, typo tokens, and 10-lens reranking.

### Verified Benchmarks (`v1.2` → `v2.0`, Compiled WASM)
- **Live Aquilla Holdout (24 unseen projects, Rotated 3-Fold, `0.58 ms/cand`):** Balanced `RawAUC 0.618 → 0.674` (`+5.7 pts`), `LenAUC 0.636 → 0.650` (`+1.5 pts`), `HeavyAUC 0.645 → 0.692` (`+4.7 pts`); Cold-Start (`< 100` pairs) `RawAUC 0.529 → 0.625` (`+9.6 pts`), `HeavyAUC 0.543 → 0.652` (`+10.9 pts`).
- **Live Aquilla Holdout (Strictly Past-Only Temporal Causal, `0.51 ms/cand`):** Balanced `RawAUC 0.633 → 0.653`, `LenAUC 0.611 → 0.632` (`+2.0 pts`), `HeavyAUC 0.676 → 0.686`.
- **Cross-Script Corruptions (13 archetypes):** Greek→ULB `0.666 → 0.720` (`+5.4 pts`); Greek→T4T `0.614 → 0.658` (`+4.4 pts`, beating `v1.2` on 11/13 archetypes).
- **8-Attack Goodhart Defense:** ULB `91.1% → 94.0%` (`arg_role_swap +9.6%`); T4T `84.8% → 87.5%` (`arg_role_swap +16.4%`).
- **Multi-Draft Best-of-8 Reranking:** `Iso+MBR` improved `52.73 → 52.84` (`49.2%` of Oracle-8 headroom).
- **WMT22 MQM (5-fold doc CV, zero training):** Segment Spearman $\rho$ improved across `en-de` (`0.102 → 0.144`), `en-ru` (`0.082 → 0.131`), and `zh-en` (`0.135 → 0.152`).

## [1.2.0] - 2026-11-30

### Added
- Initial Rust + WebAssembly release of `@frontierrnd/translation-consistency` (`FastIso v1.2`) with bit-for-bit Python golden parity, `pickBest` (`FastIso + MBR` + CPU glossary swaps + lattice stitching), `extractGlossary`, `localizeSpans`, `scanPassageDrift`, `chrfPP`, and version-stamped `postcard` binary serialization.

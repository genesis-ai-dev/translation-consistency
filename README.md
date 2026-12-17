# `@frontierrnd/translation-consistency`

Sub-millisecond, zero-pretraining, script-blind **translation consistency & anomaly detection** powered by **multi-lens relational geometry (`FastIso v2.3`, with pinned `v1.2` and `v2.0`–`v2.3` support)**, written in Rust and compiled to WebAssembly.

Score draft translations, flag likely human edits with calibrated local `conformalP` p-values, pick the best candidate (`FastIso + MBR` consensus + CPU glossary swaps), localize anomalous spans, and audit passage-level drift in **Browser Web Workers, Node.js, Tauri, or Edge runtimes** — using only the source text and the project's own checked translations.

- **Zero pretrained weights & zero GPU:** Works on any language or script (Latin, Syriac, vocalized Arabic, Indic, indigenous languages) via Unicode `L|M|N` tokenization and diacritic-stripped root skeletons.
- **11 orthogonal zero-training lenses (`v2.3`):** Relational Geometry (`Geo`), Subword IBM1 (`SubIBM`), Unbalanced Sinkhorn Optimal Transport Mass & Order (`UOTMass`, `UOTOrder`), Greedy Allosteric Parity Switches (`Parity`), Dual-Neighborhood Fluent Hallucination Contrast (`DualAlien`), Morphology-Safe Surface/Bleed/Alphabet/Delimiter Integrity (`Surface`), Rare-Word-Protected Info-Fluency (`InfoFlu`), 3-Bearing Indirect Triangulation (`Triang`: back-projection + forward-projection + symmetric reciprocal-rank echolocation), Strictly In-Language Zipfian Topography & Skip-Gram C-Scores (`ZipfSkip`), and Strictly In-Language Smoothed BLEU Anchor-Profile Triangulation (`BleuRank`) — combined via a cold-start-safe 5D Guide-Star Localized Conformal Calibrator.
- **Multi-scale passage context shunting & macro trends (`scanPassageDrift`):** Combines `W=1` vs `W=3` shunting, local `M^S vs M^T` relational matrix divergence, adjacent-verse context-bleed detection, sliding-window Zipfian burstiness divergence, harmless verse-boundary shift disentanglement, and dual-side macro trends (`heapsBetaDelta`, `lagAutocorrDelta`, `rollingInfoDrift`, `rollingEntropyDrift`, `macroDriftScore`).
- **Tiny footprint:** ~285 KB gzipped `.wasm`, `< 0.5–1.0 ms/candidate` production WASM scoring.
- **Explicit versioning with `"latest"` default:** Omit `version` (or pass `"latest"`) for `FastIso v2.3` (`"2.3.0"`), or pin `"1.2"` / `"2.0"`–`"2.3"` for reproducible evaluations. Every score and serialized binary cache stamps its exact `engineVersion`.

---

## Check a whole draft with no validated pairs

Use roughly aligned rows in reading order. Each language can use a different
script. This optional JavaScript profile runs synchronously without WASM.

```js
import {
  createCoherenceProfile,
  pairingMargin,
} from "@frontierrnd/translation-consistency";

const profile = createCoherenceProfile(pairs, { maxAnchors: 512, seed: 42 });
const verse = profile.check(0);
const exchange = profile.compare(0, 1);
const passages = profile.compare(0, 3, 3); // rows 0–2 against 3–5
const next = profile.assess({ source: newSource, target: newDraft });
```

Indices start at zero. Use `check(start, width = 1)` for indexed rows.
Use `assess` for a new pair outside the profile. Rebuild after accepted edits.
For `compare(a, b, width = 1)`, use two disjoint, equal-width blocks.
Out-of-range or overlapping blocks throw. A positive correlation favors
the current assignment. A negative one favors exchanging the blocks.

The profile samples up to 512 evenly spaced usable anchors. Each side builds
its own word and in-word trigram index with inverse document frequency.
The queried rows contribute to frequency estimates when sampled. They never
vote on themselves. Each block averages the similarities of its members.
The profile correlates source and target similarities, or their A−B differences.
Inspect the five largest absolute contributions in `witnesses`.

- `insufficient_data` covers blank blocks, fewer than eight remaining anchors
  or constant profiles. The correlation and shuffle rank are null.
- `supported` and `review_swap` require a stable sign after dropping any one
  anchor and a two-sided `shuffleP` of at most 0.05 over 199 shuffles.
  Only `compare` can suggest a swap.
- `uncertain` covers other results. Repeated lines, topic clusters and many
  comparisons can mislead the shuffle test. It measures alignment evidence.
  A wrong detail can still fit the surrounding passage.

If you already have checked pairs, use `pairingMargin(aa, ab, ba, bb)`
with four `scoreBatch` totals. The first letter selects the source and the
second selects the draft. Positive favors keeping the current assignment.
Use this only when each source should get exactly one of these two drafts.

## Install

```bash
npm install @frontierrnd/translation-consistency
```

## Quick Start

```ts
import {
  createScorer,
  deserializeScorer,
  peekSerializedVersion,
} from "@frontierrnd/translation-consistency";

// 1. Fit once from your project's validated translations (defaults to version: "latest")
const scorer = await createScorer(validatedPairs, {
  version: "latest", // or pin "1.2"
  indexCap: 1000,    // sub-ms sweet spot for echo & LM index
  maxLexicalPairs: 12000,
});

// 2. Score a batch of LLM drafts (~0.35–1.0 ms/candidate)
const scores = scorer.scoreBatch(sourceText, drafts);
// scores[i] -> { engineVersion: "2.3.0", total, residual, diagnostics, ... }

// 3. Pick Best-of-N with Soft FastIso + MBR consensus + zero-LLM CPU glossary swaps
const winner = scorer.pickBest(sourceText, drafts, {
  isoWeight: 0.45,
  glossarySwap: true,
  stitch: false,
});

// 4. Cache the compiled index in IndexedDB / disk
const blob = scorer.serialize();
const cached = await deserializeScorer(blob, { version: "latest" });
// Returns `null` if `blob` was built with an older engine version -> trigger clean rebuild!

scorer.dispose();
```

### Cloudflare Workers / Custom WASM Loading

In browsers (Vite/Webpack/Web Workers) and Node.js, WASM loads automatically. In environments that disallow dynamic `fetch`/`fs` (like Cloudflare Workers), initialize once with the static WASM export:

```ts
import { initWasm, createScorer } from "@frontierrnd/translation-consistency";
import wasmModule from "@frontierrnd/translation-consistency/wasm";

await initWasm(wasmModule);
const scorer = await createScorer(validatedPairs);
```

---

## API Overview

| Export / Method | What it does |
|---|---|
| `createScorer(pairs, opts?)` | Fits `FastIso` (`version: "latest"` -> `"2.3.0"`, or pin `"1.2"` / `"2.0"`–`"2.3"`). |
| `deserializeScorer(bytes, opts?)` | Restores a serialized index; returns `null` on version mismatch unless `{ strict: true }`. |
| `peekSerializedVersion(bytes)` | Reads the stamped `engineVersion` header without decoding the index. |
| `scorer.score(src, cand)` / `scoreBatch(src, cands)` | Returns `ScoreBreakdown` (`total`, localized `residual`, `conformalP`, 11-lens `lensZ`, and plain-English `diagnostics`). |
| `scorer.pickBest(src, cands, opts?)` | Soft `FastIso + MBR` reranker with optional monotonic CPU glossary swaps and multi-draft lattice stitching. |
| `scorer.extractGlossary(src, opts?)` | High-confidence project term hints + chapter locks. |
| `scorer.localizeSpans(src, cand, maxWindow?)` | Batched LOSO span anomaly localization, Doppler-foreign token flags, missing project terms, and `safeMaskedTemplate` (never masks rare correct OOV words). |
| `scorer.scanPassageDrift(srcs, tgts)` | Contiguous-passage audit: `W=1`/`W=3` context shunting, `contextBleedScores`, `localMatrixDivergence`, `burstinessDivergence`, `boundaryShiftIndices`, dual-side macro trend fields (`heapsBetaDelta`, `lagAutocorrDelta`, `rollingInfoDrift`, `rollingEntropyDrift`, `macroDriftScore`), `transitionIso`, and intra-passage terminology splits. |
| `chrfPP(hyp, ref)` | Pure-WASM sentence-level `chrF++` (char 1–6 + word 1–2, `beta = 2.0`). |

---

## Development

```bash
npm install
npm test        # Runs Rust unit + Python golden parity tests, builds WASM + TS, runs Node WASM tests
npm run build   # Builds dist/wasm + dist/*.js + dist/*.d.ts
```

### Repository Layout

- `crates/fast-iso-core` — Native Rust crate (usable directly in Tauri or Rust CLIs; verified against `fixtures/golden_v12.json`).
- `crates/fast-iso-wasm` — `wasm-bindgen` bridge.
- `js/src` — TypeScript ergonomic wrapper and cross-runtime WASM loader.
- `fixtures/golden_v12.json` — Golden parity fixture generated directly from Python `fast_iso_v12.py`.
- `scripts/release-check.mjs` & `scripts/release.mjs` — Shared publish-then-tag release guard and local fallback runner.

### Releasing

Pushes to `main` trigger [`.github/workflows/release.yml`](.github/workflows/release.yml), which only publishes and tags when the version in `package.json` is incremented past npm and has no premature git tag:

1. Bump the version in `package.json`, `package-lock.json`, and `Cargo.toml` (when Rust crates change), and add a `## [X.Y.Z]` section to `CHANGELOG.md`.
2. Push to `main`. GitHub Actions runs `scripts/release-check.mjs`, executes `npm test` and `npm pack --dry-run`, publishes to npm via OIDC Trusted Publishing (`--provenance --access public`), and **only after `npm publish` succeeds** creates/pushes tag `vX.Y.Z` and the GitHub Release.
3. One-time setup on npmjs.com (**Package Settings -> Trusted Publisher -> GitHub Actions**): Organization/Owner `genesis-ai-dev`, Repository `translation-consistency`, Workflow filename `release.yml`.
4. Local 2FA fallback (same publish-before-tag guarantee): run `npm run release -- --dry-run` or `npm run release`.

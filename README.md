# `@frontierrnd/translation-consistency`

Sub-millisecond, zero-pretraining, script-blind **translation consistency & anomaly detection** powered by **relational geometry (`FastIso v1.2`)**, written in Rust and compiled to WebAssembly.

Score draft translations, flag likely human edits, pick the best candidate (`FastIso + MBR` consensus + CPU glossary swaps), localize anomalous spans, and audit passage-level drift in **Browser Web Workers, Node.js, Tauri, or Edge runtimes** — using only the source text and the project's own checked translations.

- **Zero pretrained weights & zero GPU:** Works on any language or script (Latin, Syriac, vocalized Arabic, Indic, indigenous languages) via Unicode `L|M|N` tokenization and diacritic-stripped root skeletons.
- **Tiny footprint:** ~203 KB gzipped `.wasm`, ~7–15 MB RAM per project (`indexCap = 1000`), `< 1.0 ms/candidate` scoring.
- **Explicit versioning with `"latest"` default:** Pin a version (`"1.2"`) for reproducible evaluations or omit it to track `"latest"`. Every score and serialized binary cache stamps its exact `engineVersion`.

---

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
// scores[i] -> { engineVersion: "1.2.0", total, residual, diagnostics, ... }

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
| `createScorer(pairs, opts?)` | Fits `FastIso` (`version: "latest"` default, or `"1.2"`). |
| `deserializeScorer(bytes, opts?)` | Restores a serialized index; returns `null` on version mismatch unless `{ strict: true }`. |
| `peekSerializedVersion(bytes)` | Reads the stamped `engineVersion` header without decoding the index. |
| `scorer.score(src, cand)` / `scoreBatch(src, cands)` | Returns 5-channel `ScoreBreakdown`, source-difficulty `residual` (for cross-verse routing), and plain-English `diagnostics`. |
| `scorer.pickBest(src, cands, opts?)` | Soft `FastIso + MBR` reranker with optional monotonic CPU glossary swaps and multi-draft lattice stitching. |
| `scorer.extractGlossary(src, opts?)` | High-confidence project term hints + chapter locks. |
| `scorer.localizeSpans(src, cand, maxWindow?)` | Batched LOSO span anomaly localization, Doppler-foreign token flags, missing project terms, and `safeMaskedTemplate` (never masks rare correct OOV words). |
| `scorer.scanPassageDrift(srcs, tgts)` | Contiguous-passage audit: 3-verse sliding windows, adjacent-verse `transitionIso`, and intra-passage terminology splits. |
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

import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  LATEST_VERSION,
  SUPPORTED_VERSIONS,
  chrfPP,
  createScorer,
  deserializeScorer,
  peekSerializedVersion,
} from "../../dist/index.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const fixture = JSON.parse(
  fs.readFileSync(path.join(__dirname, "../../fixtures/golden_v12.json"), "utf8"),
);

function assertClose(label, got, exp, tol = 2e-3) {
  assert.ok(
    Math.abs(got - exp) <= tol,
    `${label}: got ${got.toFixed(6)}, expected ${exp.toFixed(6)} (diff ${Math.abs(got - exp).toFixed(6)} > ${tol})`,
  );
}

test("WASM golden parity with Python FastIso v1.2 (full + small corpus)", async () => {
  assert.equal(LATEST_VERSION, "2.1.0");
  assert.ok(SUPPORTED_VERSIONS.includes("latest"));
  assert.ok(SUPPORTED_VERSIONS.includes("1.2"));
  assert.ok(SUPPORTED_VERSIONS.includes("2.0"));

  const t0 = performance.now();
  const scorer = await createScorer(fixture.full_case.pairs, {
    version: "1.2",
  });
  const fitMs = performance.now() - t0;

  assert.equal(scorer.engineVersion, "1.2.0");
  assert.equal(scorer.corpusSize, 120);
  assert.equal(scorer.lexicalSize, 120);

  const s0 = performance.now();
  const scores = scorer.scoreBatch(
    fixture.full_case.source,
    fixture.full_case.candidates,
  );
  const scoreMs = performance.now() - s0;
  console.log(
    `[WASM bench] fit(120 pairs)=${fitMs.toFixed(1)} ms, scoreBatch(7 cands)=${scoreMs.toFixed(2)} ms (${(scoreMs / 7).toFixed(2)} ms/cand)`,
  );

  assert.equal(scores.length, fixture.full_case.expected.length);
  for (let i = 0; i < scores.length; i++) {
    const g = scores[i];
    const e = fixture.full_case.expected[i];
    assert.equal(g.engineVersion, "1.2.0");
    assertClose(`full[${i}].total`, g.total, e.total);
    assertClose(`full[${i}].residual`, g.residual, e.residual);
    assertClose(`full[${i}].isoProfile`, g.isoProfile, e.iso_profile);
    assertClose(`full[${i}].bidiEcho`, g.bidiEcho, e.bidi_echo);
    assertClose(`full[${i}].lexicalCons`, g.lexicalCons, e.lexical_cons);
    assertClose(`full[${i}].entityGuard`, g.entityGuard, e.entity_guard);
    assertClose(`full[${i}].halfOrder`, g.halfOrder, e.half_order);
    assertClose(`full[${i}].infoMass`, g.infoMass, e.info_mass);
    assertClose(`full[${i}].fluencyFloor`, g.fluencyFloor, e.fluency_floor);
    assertClose(`full[${i}].clonePenalty`, g.clonePenalty, e.clone_penalty);
    assertClose(`full[${i}].repPenalty`, g.repPenalty, e.rep_penalty);
  }

  // Binary serialize / deserialize roundtrip + version header checks
  const blob = scorer.serialize();
  assert.ok(blob instanceof Uint8Array && blob.byteLength > 100);
  assert.equal(await peekSerializedVersion(blob), "1.2.0");

  const restored = await deserializeScorer(blob, { version: "1.2" });
  assert.ok(restored !== null);
  const scores2 = restored.scoreBatch(
    fixture.full_case.source,
    fixture.full_case.candidates,
  );
  for (let i = 0; i < scores.length; i++) {
    assertClose(`roundtrip[${i}].total`, scores2[i].total, scores[i].total, 1e-12);
    assertClose(`roundtrip[${i}].residual`, scores2[i].residual, scores[i].residual, 1e-12);
  }

  // Simulated older blob version -> returns null by default, throws if strict: true
  const fakeOld = new Uint8Array(blob);
  // Header is: "FISO"(4) + fmtVer(2) + verLen(1) + "1.2.0"(5)
  fakeOld[9] = "1".charCodeAt(0); // mutate "1.2.0" -> "1.1.0"
  assert.equal(await peekSerializedVersion(fakeOld), "1.1.0");
  assert.equal(await deserializeScorer(fakeOld, { version: "latest" }), null);
  await assert.rejects(
    () => deserializeScorer(fakeOld, { version: "latest", strict: true }),
    /version mismatch/i,
  );

  // Small corpus fallback calibration (< 80 pairs)
  const small = await createScorer(fixture.small_case.pairs, {
    version: "1.2.0",
  });
  const sGot = small.scoreBatch(
    fixture.small_case.source,
    fixture.small_case.candidates,
  );
  for (let i = 0; i < sGot.length; i++) {
    assertClose(`small[${i}].total`, sGot[i].total, fixture.small_case.expected[i].total);
    assertClose(
      `small[${i}].isoProfile`,
      sGot[i].isoProfile,
      fixture.small_case.expected[i].iso_profile,
    );
  }

  scorer.dispose();
  restored.dispose();
  small.dispose();
});

test("version validation rejects unknown versions", async () => {
  await assert.rejects(
    () => createScorer(fixture.small_case.pairs, { version: "9.9" }),
    /unsupported FastIso version/i,
  );
});

test("pickBest, glossary extraction, span localization, passage drift, and chrfPP", async () => {
  const scorer = await createScorer(fixture.full_case.pairs);

  // pickBest chooses clean draft (index 0)
  const picked = scorer.pickBest(
    fixture.full_case.source,
    fixture.full_case.candidates,
    { isoWeight: 0.45, glossarySwap: true, stitch: true },
  );
  assert.equal(picked.engineVersion, LATEST_VERSION);
  assert.equal(picked.bestIndex, 0);
  assert.equal(picked.bestText, fixture.full_case.candidates[0]);

  // Glossary extraction finds "peter" -> "pētēros"
  const hints = scorer.extractGlossary(fixture.full_case.source);
  assert.ok(
    hints.some((h) => h.sourceTerm === "peter" && h.targets[0]?.term === "pētēros"),
  );

  // Span localization flags swapped entity token 0 ("Yōḥānnān") and produces safe Doppler mask
  const report = scorer.localizeSpans(
    fixture.full_case.source,
    fixture.full_case.candidates[1],
  );
  assert.equal(report.engineVersion, LATEST_VERSION);
  assert.ok(report.foreignTokens.length > 0);
  assert.equal(report.foreignTokens[0].tokenIndex, 0);
  assert.ok(report.safeMaskedTemplate?.startsWith("[___]"));

  // Passage drift detects coherent multi-scene passage
  const pSrcs = [
    "Peter walked to the harbor at sunrise with peace.",
    "Peter waited by the harbor at sunrise with peace.",
    "Mary spoke in the village before evening in silence.",
    "Mary called near the village before evening in silence.",
    "the shepherd carried bread into the mountain and blessed the children.",
    "the shepherd taught the crowd in the mountain and blessed the children.",
  ];
  const pTgts = [
    "Pētēros halēk̲ lə lmēnā bəṣap̄rā bəšəlāmā.",
    "Pētēros sakkī ʿal lmēnā bəṣap̄rā bəšəlāmā.",
    "Māryām mallel bə qərīṯā qəḏām ramšā bəšelyā.",
    "Māryām qərā qurbā qərīṯā qəḏām ramšā bəšelyā.",
    "rāʿyā šəqal laḥmā lə ṭūrā wəḇārek̲ ṭəlāyē.",
    "rāʿyā ʾallep̄ kenšā bə ṭūrā wəḇārek̲ ṭəlāyē.",
  ];
  const drift = scorer.scanPassageDrift(pSrcs, pTgts);
  assert.equal(drift.engineVersion, LATEST_VERSION);
  assert.ok(drift.transitionIso > 0.7);
  assert.equal(drift.termSplits.length, 0);
  assert.equal(drift.termConsistencyRate, 1);
  assert.ok(Array.isArray(drift.shuntedVerseScores) && drift.shuntedVerseScores.length === 6);
  assert.ok(Array.isArray(drift.contextBleedScores) && drift.contextBleedScores.length === 6);
  assert.ok(Array.isArray(drift.localMatrixDivergence) && drift.localMatrixDivergence.length === 6);
  assert.ok(Array.isArray(drift.burstinessDivergence) && drift.burstinessDivergence.length === 6);
  assert.ok(Array.isArray(drift.boundaryShiftIndices));

  // Pure-WASM chrF++ sanity
  assert.equal(await chrfPP("hello world", "hello world"), 100);
  assert.equal(await chrfPP("", "hello"), 0);
  const partial = await chrfPP("hello world", "hello there");
  assert.ok(partial > 20 && partial < 80);

  scorer.dispose();
});

test("FastIso v2.0 multi-lens scoring, conformalP, digit/typo/order alarms, cold-start, and serialization", async () => {
  assert.ok(SUPPORTED_VERSIONS.includes("2.0"));
  const scorer = await createScorer(fixture.full_case.pairs, { version: "2.0" });
  assert.equal(scorer.engineVersion, "2.1.0");

  const scores = scorer.scoreBatch(fixture.full_case.source, fixture.full_case.candidates);
  assert.equal(scores.length, fixture.full_case.candidates.length);
  assert.equal(scores[0].engineVersion, "2.1.0");
  assert.ok(typeof scores[0].conformalP === "number" && scores[0].conformalP > 0 && scores[0].conformalP <= 1);
  assert.ok(Array.isArray(scores[0].lensZ) && scores[0].lensZ.length === 10);

  // Clean gold (index 0) must outscore every corrupted candidate on both total and residual
  for (let i = 1; i < scores.length; i++) {
    assert.ok(scores[0].total > scores[i].total, `v2.0 total: clean <= corrupt[${i}]`);
    assert.ok(scores[0].residual > scores[i].residual, `v2.0 residual: clean <= corrupt[${i}]`);
  }

  // Number mismatch detection
  const numScores = scorer.scoreBatch("Peter walked 12 miles to the harbor.", [
    "Pētēros halēk̲ 12 lə lmēnā.",
    "Pētēros halēk̲ 40 lə lmēnā.",
  ]);
  assert.ok(numScores[0].residual > numScores[1].residual);
  assert.ok(numScores[1].diagnostics.some((d) => d.includes("number or digit mismatch")));

  // Untranslated source-language bleed & foreign target alphabet detection
  const bleedScores = scorer.scoreBatch("Peter walked to the harbor at sunrise.", [
    "Pētēros halēk̲ lə lmēnā bəṣap̄rā.",
    "Pētēros walked to harbor bəṣap̄rā.",
    "Pētēros halēk̲ lə lmēnā ## [unclosed",
  ]);
  assert.ok(bleedScores[0].residual > bleedScores[1].residual);
  assert.ok(bleedScores[1].diagnostics.some((d) => d.includes("untranslated source word")));
  assert.ok(bleedScores[0].residual > bleedScores[2].residual);
  assert.ok(bleedScores[2].diagnostics.some((d) => d.includes("outside project target alphabet")));

  // Binary roundtrip & version isolation (v2.0 blob rejected by v1.2 selector)
  const blob = scorer.serialize();
  assert.equal(await peekSerializedVersion(blob), "2.1.0");
  assert.equal(await deserializeScorer(blob, { version: "1.2" }), null);
  const restored = await deserializeScorer(blob, { version: "2.0" });
  assert.ok(restored !== null);
  const scores2 = restored.scoreBatch(fixture.full_case.source, fixture.full_case.candidates);
  for (let i = 0; i < scores.length; i++) {
    assertClose(`v20 roundtrip[${i}].residual`, scores2[i].residual, scores[i].residual, 1e-12);
    assertClose(`v20 roundtrip[${i}].conformalP`, scores2[i].conformalP, scores[i].conformalP, 1e-12);
  }

  // Cold-start (< 80 pairs) works cleanly with conformalP
  const small = await createScorer(fixture.small_case.pairs, { version: "2.0" });
  const sGot = small.scoreBatch(fixture.small_case.source, fixture.small_case.candidates);
  assert.ok(sGot[0].total > sGot[1].total);
  assert.ok(typeof sGot[0].conformalP === "number");

  scorer.dispose();
  restored.dispose();
  small.dispose();
});

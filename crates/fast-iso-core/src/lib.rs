pub mod bleu;
pub mod chrf;
pub mod conformal;
pub mod ibm1;
pub mod lm;
pub mod parity;
pub mod profile;
pub mod scorer_v12;
pub mod scorer_v20;
pub mod span;
pub mod text;
pub mod tfidf;
pub mod uot;

use std::fmt;

pub use chrf::chrf_pp;
pub use scorer_v12::{FitOptions, FastIsoV12, ParallelPair, ScoreBreakdown, ENGINE_VERSION_V12};
pub use scorer_v20::{FastIsoV20, ENGINE_VERSION_V20};
pub use span::{
    extract_verse_glossary, localize_anomalous_spans, pick_best, scan_passage_drift,
    GlossaryHint, GlossaryOptions, GlossaryTarget, MissingTerm, PassageDriftReport,
    PickBestOptions, PickBestResult, SeamGap, SpanAnomalyReport, TermSplit, TokenFlag,
};

pub const LATEST_VERSION: &str = ENGINE_VERSION_V20;
pub const SUPPORTED_VERSIONS: &[&str] = &[
    "1.2", "1.2.0", "2.0", "2.0.0", "2.1", "2.1.0", "2.2", "2.2.0", "2.3", "2.3.0",
];

const MAGIC: &[u8; 4] = b"FISO";
const BINARY_FORMAT_VERSION: u16 = 3;

#[derive(Debug, Clone)]
pub enum FastIsoError {
    UnsupportedVersion(String),
    InvalidBinary(&'static str),
    VersionMismatch { found: String, expected: String },
    CodecError(String),
}

impl fmt::Display for FastIsoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported FastIso version '{v}' (supported: 'latest', '1.2', '1.2.0', '2.0', '2.0.0', '2.1', '2.1.0', '2.2', '2.2.0', '2.3', '2.3.0')")
            }
            Self::InvalidBinary(msg) => write!(f, "invalid FastIso binary blob: {msg}"),
            Self::VersionMismatch { found, expected } => {
                write!(f, "FastIso index version mismatch: blob has '{found}', requested '{expected}'")
            }
            Self::CodecError(msg) => write!(f, "FastIso codec error: {msg}"),
        }
    }
}

impl std::error::Error for FastIsoError {}

/// Resolve `"latest"` or a pinned version selector (e.g. `"1.2"` -> `"1.2.0"`, `"2.0"` -> `"2.3.0"`).
pub fn resolve_version(selector: &str) -> Result<&'static str, FastIsoError> {
    match selector.trim() {
        "" | "latest" => Ok(LATEST_VERSION),
        "1.2" | "1.2.0" => Ok(ENGINE_VERSION_V12),
        "2.0" | "2.0.0" | "2.1" | "2.1.0" | "2.2" | "2.2.0" | "2.3" | "2.3.0" => {
            Ok(ENGINE_VERSION_V20)
        }
        other => Err(FastIsoError::UnsupportedVersion(other.to_string())),
    }
}

/// Version-dispatched FastIso scorer wrapper.
#[derive(Debug, Clone)]
pub enum FastIso {
    V12(FastIsoV12),
    V20(FastIsoV20),
}

impl FastIso {
    pub fn fit(pairs: &[ParallelPair], opts: &FitOptions) -> Result<Self, FastIsoError> {
        let resolved = resolve_version(&opts.version)?;
        match resolved {
            ENGINE_VERSION_V12 => Ok(Self::V12(FastIsoV12::fit(pairs, opts))),
            ENGINE_VERSION_V20 => Ok(Self::V20(FastIsoV20::fit(pairs, opts))),
            _ => Err(FastIsoError::UnsupportedVersion(opts.version.clone())),
        }
    }

    pub fn engine_version(&self) -> &str {
        match self {
            Self::V12(s) => &s.engine_version,
            Self::V20(s) => &s.engine_version,
        }
    }

    pub fn n_corpus(&self) -> usize {
        match self {
            Self::V12(s) => s.n_corpus,
            Self::V20(s) => s.base.n_corpus,
        }
    }

    pub fn n_lexical(&self) -> usize {
        match self {
            Self::V12(s) => s.n_lexical,
            Self::V20(s) => s.base.n_lexical,
        }
    }

    pub fn score_batch(&self, source: &str, candidates: &[&str]) -> Vec<ScoreBreakdown> {
        match self {
            Self::V12(s) => s.score_batch(source, candidates),
            Self::V20(s) => s.score_batch(source, candidates),
        }
    }

    pub fn pick_best(
        &self,
        source: &str,
        candidates: &[&str],
        opts: &PickBestOptions,
    ) -> PickBestResult {
        match self {
            Self::V12(s) => pick_best(s, source, candidates, opts),
            Self::V20(s) => s.pick_best(source, candidates, opts),
        }
    }

    pub fn extract_glossary(&self, source: &str, opts: &GlossaryOptions) -> Vec<GlossaryHint> {
        match self {
            Self::V12(s) => extract_verse_glossary(s, source, opts),
            Self::V20(s) => s.extract_glossary(source, opts),
        }
    }

    pub fn localize_spans(
        &self,
        source: &str,
        candidate: &str,
        max_window: usize,
    ) -> SpanAnomalyReport {
        match self {
            Self::V12(s) => localize_anomalous_spans(s, source, candidate, max_window),
            Self::V20(s) => s.localize_spans(source, candidate, max_window),
        }
    }

    pub fn scan_passage_drift(&self, sources: &[&str], targets: &[&str]) -> PassageDriftReport {
        match self {
            Self::V12(s) => scan_passage_drift(s, sources, targets),
            Self::V20(s) => s.scan_passage_drift(sources, targets),
        }
    }

    /// Serialize into a compact version-stamped binary blob (`FISO` header + version + postcard payload).
    pub fn serialize(&self) -> Result<Vec<u8>, FastIsoError> {
        let ver = self.engine_version().as_bytes();
        let payload = match self {
            Self::V12(s) => postcard::to_allocvec(s).map_err(|e| FastIsoError::CodecError(e.to_string()))?,
            Self::V20(s) => postcard::to_allocvec(s).map_err(|e| FastIsoError::CodecError(e.to_string()))?,
        };
        let mut out = Vec::with_capacity(4 + 2 + 1 + ver.len() + payload.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&BINARY_FORMAT_VERSION.to_le_bytes());
        out.push(ver.len() as u8);
        out.extend_from_slice(ver);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Peek the engine version stamped inside a serialized blob without decoding the full index.
    pub fn peek_serialized_version(bytes: &[u8]) -> Result<String, FastIsoError> {
        if bytes.len() < 7 {
            return Err(FastIsoError::InvalidBinary("truncated header"));
        }
        if &bytes[0..4] != MAGIC {
            return Err(FastIsoError::InvalidBinary("bad magic bytes"));
        }
        let fmt_ver = u16::from_le_bytes([bytes[4], bytes[5]]);
        if fmt_ver != BINARY_FORMAT_VERSION {
            return Err(FastIsoError::InvalidBinary("unsupported binary format version"));
        }
        let ver_len = bytes[6] as usize;
        if bytes.len() < 7 + ver_len {
            return Err(FastIsoError::InvalidBinary("truncated version string"));
        }
        let ver = std::str::from_utf8(&bytes[7..7 + ver_len])
            .map_err(|_| FastIsoError::InvalidBinary("non-utf8 version string"))?;
        Ok(ver.to_string())
    }

    /// Deserialize a version-stamped index blob, checking compatibility against `version_selector` (`"latest"` or pinned).
    pub fn deserialize(bytes: &[u8], version_selector: &str) -> Result<Self, FastIsoError> {
        let expected = resolve_version(version_selector)?;
        let found = Self::peek_serialized_version(bytes)?;
        if found != expected {
            return Err(FastIsoError::VersionMismatch {
                found,
                expected: expected.to_string(),
            });
        }
        let header_len = 7 + found.len();
        let payload = &bytes[header_len..];
        match expected {
            ENGINE_VERSION_V12 => {
                let mut inner: FastIsoV12 = postcard::from_bytes(payload)
                    .map_err(|e| FastIsoError::CodecError(e.to_string()))?;
                inner.rebuild_transient_indexes();
                Ok(Self::V12(inner))
            }
            ENGINE_VERSION_V20 => {
                let mut inner: FastIsoV20 = postcard::from_bytes(payload)
                    .map_err(|e| FastIsoError::CodecError(e.to_string()))?;
                inner.rebuild_transient_indexes();
                Ok(Self::V20(inner))
            }
            _ => Err(FastIsoError::UnsupportedVersion(version_selector.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct GoldenExpected {
        total: f64,
        residual: f64,
        iso_profile: f64,
        bidi_echo: f64,
        lexical_cons: f64,
        entity_guard: f64,
        half_order: f64,
        info_mass: f64,
        fluency_floor: f64,
        clone_penalty: f64,
        rep_penalty: f64,
        source_max_idf: f64,
    }

    #[derive(Deserialize)]
    struct GoldenCase {
        pairs: Vec<ParallelPair>,
        source: String,
        candidates: Vec<String>,
        expected: Vec<GoldenExpected>,
    }

    #[derive(Deserialize)]
    struct GoldenFixture {
        engine_version: String,
        full_case: GoldenCase,
        small_case: GoldenCase,
    }

    fn assert_close(label: &str, got: f64, exp: f64, tol: f64) {
        assert!(
            (got - exp).abs() <= tol,
            "{label}: got {got:.6}, expected {exp:.6} (diff {:.6} > tol {tol})",
            (got - exp).abs()
        );
    }

    #[test]
    fn golden_parity_with_python_v12() {
        let raw = include_str!("../../../fixtures/golden_v12.json");
        let fix: GoldenFixture = serde_json::from_str(raw).expect("parse golden_v12.json");
        assert_eq!(fix.engine_version, ENGINE_VERSION_V12);

        // 1. Full 120-pair case (OOF calibration + 6x6 Ridge residualizer + FastSubwordIBM1)
        let v12_opts = FitOptions {
            version: "1.2".to_string(),
            ..Default::default()
        };
        let scorer = FastIso::fit(&fix.full_case.pairs, &v12_opts).unwrap();
        assert_eq!(scorer.engine_version(), "1.2.0");

        let c_refs: Vec<&str> = fix.full_case.candidates.iter().map(|s| s.as_str()).collect();
        let got = scorer.score_batch(&fix.full_case.source, &c_refs);
        assert_eq!(got.len(), fix.full_case.expected.len());

        for (i, (g, e)) in got.iter().zip(fix.full_case.expected.iter()).enumerate() {
            assert_close(&format!("full[{i}].total"), g.total, e.total, 2e-3);
            assert_close(&format!("full[{i}].residual"), g.residual, e.residual, 2e-3);
            assert_close(&format!("full[{i}].iso_profile"), g.iso_profile, e.iso_profile, 2e-3);
            assert_close(&format!("full[{i}].bidi_echo"), g.bidi_echo, e.bidi_echo, 2e-3);
            assert_close(&format!("full[{i}].lexical_cons"), g.lexical_cons, e.lexical_cons, 2e-3);
            assert_close(&format!("full[{i}].entity_guard"), g.entity_guard, e.entity_guard, 2e-3);
            assert_close(&format!("full[{i}].half_order"), g.half_order, e.half_order, 2e-3);
            assert_close(&format!("full[{i}].info_mass"), g.info_mass, e.info_mass, 2e-3);
            assert_close(&format!("full[{i}].fluency_floor"), g.fluency_floor, e.fluency_floor, 2e-3);
            assert_close(&format!("full[{i}].clone_penalty"), g.clone_penalty, e.clone_penalty, 2e-3);
            assert_close(&format!("full[{i}].rep_penalty"), g.rep_penalty, e.rep_penalty, 2e-3);
            assert_close(&format!("full[{i}].source_max_idf"), g.source_max_idf, e.source_max_idf, 2e-3);
        }

        // 2. Binary serialize -> deserialize roundtrip must be bit-identical
        let blob = scorer.serialize().unwrap();
        assert_eq!(FastIso::peek_serialized_version(&blob).unwrap(), "1.2.0");
        assert!(FastIso::deserialize(&blob, "latest").is_err());
        let restored = FastIso::deserialize(&blob, "1.2").unwrap();
        let got2 = restored.score_batch(&fix.full_case.source, &c_refs);
        for (a, b) in got.iter().zip(got2.iter()) {
            assert!((a.total - b.total).abs() < 1e-12);
            assert!((a.residual - b.residual).abs() < 1e-12);
        }

        // 3. Small corpus (< 80 pairs) fallback calibration parity
        let small = FastIso::fit(
            &fix.small_case.pairs,
            &FitOptions {
                version: "1.2".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        let sc_refs: Vec<&str> = fix.small_case.candidates.iter().map(|s| s.as_str()).collect();
        let sgot = small.score_batch(&fix.small_case.source, &sc_refs);
        for (i, (g, e)) in sgot.iter().zip(fix.small_case.expected.iter()).enumerate() {
            assert_close(&format!("small[{i}].total"), g.total, e.total, 2e-3);
            assert_close(&format!("small[{i}].iso_profile"), g.iso_profile, e.iso_profile, 2e-3);
            assert_close(&format!("small[{i}].info_mass"), g.info_mass, e.info_mass, 2e-3);
        }
    }

    #[test]
    fn pick_best_glossary_span_and_passage_drift() {
        let raw = include_str!("../../../fixtures/golden_v12.json");
        let fix: GoldenFixture = serde_json::from_str(raw).unwrap();
        let scorer = FastIso::fit(&fix.full_case.pairs, &FitOptions::default()).unwrap();

        // pick_best must pick the clean translation over entity_swap/trunc/word_salad/rep_loop
        let c_refs: Vec<&str> = fix.full_case.candidates.iter().map(|s| s.as_str()).collect();
        let picked = scorer.pick_best(&fix.full_case.source, &c_refs, &PickBestOptions::default());
        assert_eq!(picked.best_index, 0);
        assert_eq!(picked.engine_version, LATEST_VERSION);

        // Glossary should map "peter" -> "pētēros" and "harbor" -> "lmēnā"
        let hints = scorer.extract_glossary(&fix.full_case.source, &GlossaryOptions::default());
        assert!(hints.iter().any(|h| h.source_term == "peter" && h.targets[0].term == "pētēros"));

        // Localize spans on entity_swap ("Yōḥānnān" instead of "Pētēros") should flag token 0 as foreign
        let rep = scorer.localize_spans(&fix.full_case.source, &fix.full_case.candidates[1], 2);
        assert!(!rep.foreign_tokens.is_empty());
        assert_eq!(rep.foreign_tokens[0].token_index, 0);
        assert!(rep.safe_masked_template.as_deref().unwrap_or("").starts_with("[___]"));

        // Passage drift over a multi-scene passage with repeated terms & scene transitions
        let p_srcs = [
            "Peter walked to the harbor at sunrise with peace.",
            "Peter waited by the harbor at sunrise with peace.",
            "Mary spoke in the village before evening in silence.",
            "Mary called near the village before evening in silence.",
            "the shepherd carried bread into the mountain and blessed the children.",
            "the shepherd taught the crowd in the mountain and blessed the children.",
        ];
        let p_tgts = [
            "Pētēros halēk̲ lə lmēnā bəṣap̄rā bəšəlāmā.",
            "Pētēros sakkī ʿal lmēnā bəṣap̄rā bəšəlāmā.",
            "Māryām mallel bə qərīṯā qəḏām ramšā bəšelyā.",
            "Māryām qərā qurbā qərīṯā qəḏām ramšā bəšelyā.",
            "rāʿyā šəqal laḥmā lə ṭūrā wəḇārek̲ ṭəlāyē.",
            "rāʿyā ʾallep̄ kenšā bə ṭūrā wəḇārek̲ ṭəlāyē.",
        ];
        let drift = scorer.scan_passage_drift(&p_srcs, &p_tgts);
        assert_eq!(drift.verse_iso_scores.len(), 6);
        assert!(
            drift.transition_iso > 0.7,
            "expected high transition_iso on coherent multi-scene passage, got {}",
            drift.transition_iso
        );
        assert_eq!(drift.term_splits.len(), 0);
        assert!((drift.term_consistency_rate - 1.0).abs() < 1e-9);

        // Version mismatch test on deserialize
        let blob = scorer.serialize().unwrap();
        assert!(FastIso::deserialize(&blob, "9.9").is_err());
    }

    #[test]
    fn fast_iso_v20_end_to_end_and_serialization() {
        let raw = include_str!("../../../fixtures/golden_v12.json");
        let fix: GoldenFixture = serde_json::from_str(raw).unwrap();
        let scorer = FastIso::fit(
            &fix.full_case.pairs,
            &FitOptions {
                version: "2.0".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(scorer.engine_version(), ENGINE_VERSION_V20);

        let c_refs: Vec<&str> = fix.full_case.candidates.iter().map(|s| s.as_str()).collect();
        let scores = scorer.score_batch(&fix.full_case.source, &c_refs);
        assert_eq!(scores.len(), c_refs.len());
        // Clean gold candidate (index 0) must strictly outscore every corruption (indices 1..end)
        for i in 1..scores.len() {
            assert!(
                scores[0].total > scores[i].total,
                "v2.0 total: clean ({:.3}) should beat corrupt[{i}] ({:.3})",
                scores[0].total,
                scores[i].total
            );
            assert!(
                scores[0].residual > scores[i].residual,
                "v2.0 residual: clean ({:.3}) should beat corrupt[{i}] ({:.3})",
                scores[0].residual,
                scores[i].residual
            );
        }
        assert!(scores[0].conformal_p.is_some());
        assert_eq!(scores[0].lens_z.as_ref().map(|v| v.len()), Some(11));

        // Digit mismatch guard
        let num_scores = scorer.score_batch(
            "Peter walked 12 miles to the harbor.",
            &[
                "Pētēros halēk̲ 12 lə lmēnā.",
                "Pētēros halēk̲ 40 lə lmēnā.",
            ],
        );
        assert!(num_scores[0].residual > num_scores[1].residual);
        assert!(num_scores[1]
            .diagnostics
            .iter()
            .any(|d| d.contains("number or digit mismatch")));

        // Binary roundtrip must be bit-identical and version-checked
        let blob = scorer.serialize().unwrap();
        assert_eq!(FastIso::peek_serialized_version(&blob).unwrap(), "2.3.0");
        assert!(FastIso::deserialize(&blob, "1.2").is_err());
        let mut stale_fmt = blob.clone();
        stale_fmt[4] = 2; // BINARY_FORMAT_VERSION = 2
        stale_fmt[5] = 0;
        assert!(FastIso::deserialize(&stale_fmt, "latest").is_err());
        let restored = FastIso::deserialize(&blob, "2.0").unwrap();
        let scores2 = restored.score_batch(&fix.full_case.source, &c_refs);
        for (a, b) in scores.iter().zip(scores2.iter()) {
            assert!((a.total - b.total).abs() < 1e-12);
            assert!((a.residual - b.residual).abs() < 1e-12);
            assert!((a.conformal_p.unwrap() - b.conformal_p.unwrap()).abs() < 1e-12);
        }

        // Cold-start (< 80 pairs) must NOT zero out scoring or panic
        let small = FastIso::fit(
            &fix.small_case.pairs,
            &FitOptions {
                version: "2.0".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        let sc_refs: Vec<&str> = fix.small_case.candidates.iter().map(|s| s.as_str()).collect();
        let s_scores = small.score_batch(&fix.small_case.source, &sc_refs);
        assert!(s_scores[0].total > s_scores[1].total);
        assert!(s_scores[0].conformal_p.is_some());
    }

    #[test]
    fn v20_trust_calibrated_spans_and_universal_morphology() {
        // Realistic cold-start Greek->English corpus (20 distinct verses) where θεοῦ (genitive) appears often
        // while θεόν (accusative) and σκηνοπηγία (hapax) never appeared in training.
        let raw_pairs = [
            ("ὁ ἄρτος τοῦ θεοῦ ἐστιν ὁ καταβαίνων ἐκ τοῦ οὐρανοῦ.", "The bread of God is the one who comes down from heaven."),
            ("οὗτος ἐστιν ὁ υἱὸς τοῦ θεοῦ ὁ ζῶν.", "This is the living Son of God."),
            ("οἱ μαθηταὶ ἐπίστευσαν εἰς τὸν λόγον τοῦ θεοῦ.", "The disciples believed in the word of God."),
            ("ἔργον τοῦ θεοῦ ἐστιν ἵνα πιστεύητε εἰς ὃν ἀπέστειλεν.", "The work of God is that you believe in the one he sent."),
            ("ὁ Ἰησοῦς εἶπεν τοῖς μαθηταῖς αὐτοῦ περὶ τῆς ζωῆς.", "Jesus spoke to his disciples about eternal life."),
            ("πολλοὶ ἐκ τοῦ ὄχλου ἤκουσαν τοὺς λόγους αὐτοῦ.", "Many from the crowd heard his words."),
            ("μετὰ ταῦτα ἀπῆλθεν ὁ Ἰησοῦς πέραν τῆς θαλάσσης.", "After these things Jesus went across the sea."),
            ("ἠκολούθει δὲ αὐτῷ ὄχλος πολύς ὅτι ἐθεώρουν τὰ σημεῖα.", "A large crowd followed him because they saw the signs."),
            ("ἀνῆλθεν δὲ εἰς τὸ ὄρος Ἰησοῦς μετὰ τῶν μαθητῶν αὐτοῦ.", "Jesus went up the mountain with his disciples."),
            ("ἦν δὲ ἐγγὺς τὸ πάσχα ἡ ἑορτὴ τῶν Ἰουδαίων.", "Now the Passover, the Jewish festival, was near."),
            ("ἔλαβεν οὖν τοὺς ἄρτους ὁ Ἰησοῦς καὶ εὐχαριστήσας διέδωκεν.", "So Jesus took the loaves, gave thanks, and distributed them."),
            ("οἱ δὲ ἄνθρωποι ἰδόντες ὃ ἐποίησεν σημεῖον ἔλεγον.", "When the people saw the sign he performed, they said."),
            ("λέγει αὐτοῖς ὁ Ἰησοῦς ἐγώ εἰμι ὁ ἄρτος τῆς ζωῆς.", "Jesus told them, I am the bread of life."),
            ("πᾶν ὃ δίδωσίν μοι ὁ πατὴρ πρὸς ἐμὲ ἥξει.", "Everyone the Father gives me will come to me."),
            ("τοῦτο γάρ ἐστιν τὸ θέλημα τοῦ πατρός μου τοῦ θεοῦ.", "For this is the will of my Father God."),
            ("οὐδεὶς δύναται ἐλθεῖν πρός με ἐὰν μὴ ὁ πατὴρ ἑλκύσῃ.", "No one can come to me unless the Father draws him."),
            ("ἀμὴν ἀμὴν λέγω ὑμῖν ὁ πιστεύων ἔχει ζωὴν αἰώνιον.", "Truly I tell you, the one who believes has eternal life."),
            ("τὰ ῥήματα ἃ ἐγὼ λελάληκα ὑμῖν πνεῦμά ἐστιν καὶ ζωή.", "The words I have spoken to you are spirit and life."),
            ("ἀπεκρίθη αὐτῷ Σίμων Πέτρος κύριε πρὸς τίνα ἀπελευσόμεθα.", "Simon Peter answered him, Lord, to whom shall we go?"),
            ("ἡμεῖς πεπιστεύκαμεν καὶ ἐγνώκαμεν ὅτι σὺ εἶ ὁ ἅγιος τοῦ θεοῦ.", "We have believed and come to know that you are the Holy One of God."),
        ];
        let pairs: Vec<ParallelPair> = raw_pairs
            .iter()
            .map(|(s, t)| ParallelPair {
                source: (*s).to_string(),
                target: (*t).to_string(),
            })
            .collect();
        let scorer = FastIso::fit(
            &pairs,
            &FitOptions {
                version: "2.0".to_string(),
                ..Default::default()
            },
        )
        .unwrap();

        // 1. Inflected Greek θεόν/θεὸς must NOT flag "God" as a foreign hallucination!
        let rep_jhn1 = scorer.localize_spans(
            "Ἐν ἀρχῇ ἦν ὁ λόγος, καὶ ὁ λόγος ἦν πρὸς τὸν θεόν, καὶ θεὸς ἦν ὁ λόγος.",
            "In the beginning was the Word, and the Word was with God, and the Word was God.",
            2,
        );
        assert!(
            !rep_jhn1.foreign_tokens.iter().any(|f| f.token.eq_ignore_ascii_case("god")),
            "inflected Greek θεόν/θεὸς must not flag God: {:?}",
            rep_jhn1.foreign_tokens
        );

        // 2. Healthy verse with hapax noun ("Shelters" for σκηνοπηγία) must NOT emit worstSpan or foreignTokens!
        let rep_hapax = scorer.localize_spans(
            "ἦν δὲ ἐγγὺς ἡ ἑορτὴ τῶν Ἰουδαίων ἡ σκηνοπηγία.",
            "Now the Jewish festival of Shelters was near.",
            2,
        );
        assert!(
            rep_hapax.worst_span_idx.is_none(),
            "healthy hapax verse must not flag worst_span: {:?}",
            rep_hapax
        );
        assert!(rep_hapax.foreign_tokens.is_empty());

        // 3. Short 4-letter minimal pairs ("near" vs "fear", "than" vs "that") must NOT be flagged as typos!
        let rep_min = scorer.localize_spans(
            "πολλοὶ ἐκ τοῦ ὄχλου ἤκουσαν τοὺς λόγους αὐτοῦ.",
            "Many from the crowd near that place heard his words.",
            2,
        );
        assert!(
            !rep_min.foreign_tokens.iter().any(|f| f.token == "near" || f.token == "that"),
            "short minimal pairs must not trigger typo flags: {:?}",
            rep_min.foreign_tokens
        );

        // 4. Genuine deterministic defects (Greek script bleed, interior typo, unmatched number) MUST be localized with reasons!
        let rep_bleed = scorer.localize_spans(
            "ὁ Ἰησοῦς εἶπεν τοῖς μαθηταῖς αὐτοῦ.",
            "Jesus spoke to his μαθηταῖς today.",
            2,
        );
        assert!(
            rep_bleed.foreign_tokens.iter().any(|f| f.token == "μαθηταῖς" && f.reason.is_some()),
            "Greek bleed must be localized: {:?}",
            rep_bleed.foreign_tokens
        );

        let rep_typo = scorer.localize_spans(
            "ὁ Ἰησοῦς εἶπεν τοῖς μαθηταῖς αὐτοῦ περὶ τῆς ζωῆς.",
            "Jseus spoke to his disciples about eternal life.",
            2,
        );
        assert!(
            rep_typo.foreign_tokens.iter().any(|f| f.token == "Jseus" && f.reason.as_deref().unwrap_or("").contains("typo")),
            "interior transposition typo must be localized: {:?}",
            rep_typo.foreign_tokens
        );

        let rep_num = scorer.localize_spans(
            "οἱ μαθηταὶ ἐπίστευσαν εἰς τὸν λόγον τοῦ θεοῦ.",
            "The 47 disciples believed in the word of God.",
            2,
        );
        assert!(
            rep_num.foreign_tokens.iter().any(|f| f.token == "47" && f.reason.as_deref().unwrap_or("").contains("number")),
            "unsupported number must be localized: {:?}",
            rep_num.foreign_tokens
        );
    }

    #[test]
    fn v23_passage_macro_trends_detects_truncation_and_flattening() {
        let raw = include_str!("../../../fixtures/golden_v12.json");
        let fix: GoldenFixture = serde_json::from_str(raw).unwrap();
        let scorer = FastIso::fit(
            &fix.full_case.pairs,
            &FitOptions {
                version: "2.3.0".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        let win_pairs = &fix.full_case.pairs[..20];
        let ws: Vec<&str> = win_pairs.iter().map(|p| p.source.as_str()).collect();
        let wt_clean: Vec<&str> = win_pairs.iter().map(|p| p.target.as_str()).collect();

        let rep_clean = scorer.scan_passage_drift(&ws, &wt_clean);
        assert!(rep_clean.heaps_beta_delta.unwrap().is_finite());
        assert!(rep_clean.lag_autocorr_delta.unwrap().is_finite());
        assert_eq!(rep_clean.rolling_info_drift.as_ref().map(|v| v.len()), Some(20));
        assert_eq!(rep_clean.rolling_entropy_drift.as_ref().map(|v| v.len()), Some(20));
        assert!(rep_clean.macro_drift_score.unwrap().is_finite());

        // Mid-chapter truncation across verses 6..14
        let wt_trunc: Vec<String> = wt_clean
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                if (6..=14).contains(&i) {
                    t.split_whitespace().take(2).collect::<Vec<_>>().join(" ")
                } else {
                    t.to_string()
                }
            })
            .collect();
        let wt_trunc_refs: Vec<&str> = wt_trunc.iter().map(|s| s.as_str()).collect();
        let rep_trunc = scorer.scan_passage_drift(&ws, &wt_trunc_refs);
        assert!(
            rep_trunc.macro_drift_score.unwrap() > rep_clean.macro_drift_score.unwrap() + 0.5,
            "mid-chapter truncation must raise macro_drift_score: clean={:?} trunc={:?}",
            rep_clean.macro_drift_score,
            rep_trunc.macro_drift_score
        );

        // AI lexical flattening: replace all target lines with repetitive 3-word filler
        let wt_flat: Vec<&str> = vec!["Pētēros halēk̲ bəšəlāmā"; 20];
        let rep_flat = scorer.scan_passage_drift(&ws, &wt_flat);
        assert!(
            rep_flat.heaps_beta_delta.unwrap() > rep_clean.heaps_beta_delta.unwrap() + 0.5,
            "vocabulary collapse must spike heaps_beta_delta: clean={:?} flat={:?}",
            rep_clean.heaps_beta_delta,
            rep_flat.heaps_beta_delta
        );
    }
}

use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};

use crate::conformal::{
    CalRow, GuideStarCalibrator, LENS_DUAL_ALIEN, LENS_GEO, LENS_INFO_FLU, LENS_PARITY,
    LENS_SUB_IBM, LENS_SURFACE, LENS_TRIANG, LENS_UOT_MASS, LENS_UOT_ORDER, LENS_ZIPF_SKIP,
    N_LENSES,
};
use crate::parity::ParityAndSurface;
use crate::profile::{IndirectZipfSkipProfile, ZipfSkipScore};
use crate::scorer_v12::{FastIsoV12, FitOptions, ParallelPair, ScoreBreakdown};
use crate::span::{
    extract_verse_glossary, localize_anomalous_spans, pick_best, scan_passage_drift,
    GlossaryHint, GlossaryOptions, MissingTerm, PassageDriftReport, PickBestOptions,
    PickBestResult, SpanAnomalyReport, TokenFlag,
};
use crate::text::{split_surface_spans, tokenize};
use crate::tfidf::TfidfMatrix;
use crate::uot::FastAlignUot;

pub const ENGINE_VERSION_V20: &str = "2.0.0";

/// Compact source-neighborhood inverted index for Dual-Neighborhood fluent-hallucination contrast.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalNeighborIndex {
    pub n_docs: usize,
    pub tgt_sets: Vec<Vec<String>>,
    pub src_inv: AHashMap<String, Vec<u32>>,
}

impl LocalNeighborIndex {
    pub fn fit(src_toks: &[Vec<String>], tgt_toks: &[Vec<String>], cap: usize) -> Self {
        let total = src_toks.len().min(tgt_toks.len());
        let n = total.min(cap);
        let step = if n > 0 { total as f64 / n as f64 } else { 1.0 };

        let mut tgt_sets: Vec<Vec<String>> = Vec::with_capacity(n);
        let mut src_inv: AHashMap<String, Vec<u32>> = AHashMap::new();

        for i in 0..n {
            let idx = (i as f64 * step) as usize;
            let mut su: Vec<&str> = src_toks[idx].iter().map(|s| s.as_str()).collect();
            su.sort_unstable();
            su.dedup();
            for s in su {
                src_inv.entry(s.to_string()).or_default().push(i as u32);
            }
            let mut tu: Vec<String> = tgt_toks[idx].clone();
            tu.sort_unstable();
            tu.dedup();
            tgt_sets.push(tu);
        }

        Self {
            n_docs: n,
            tgt_sets,
            src_inv,
        }
    }

    pub fn top_neighbors(&self, sw: &[String], s_df: &AHashMap<String, u32>, log_n: f64, k: usize) -> Vec<usize> {
        if self.n_docs == 0 || sw.is_empty() {
            return Vec::new();
        }
        let mut scores: AHashMap<u32, f64> = AHashMap::new();
        let mut seen: AHashSet<&str> = AHashSet::with_capacity(sw.len());
        for w in sw {
            if !seen.insert(w.as_str()) {
                continue;
            }
            if let Some(post) = self.src_inv.get(w.as_str()) {
                let df = s_df.get(w.as_str()).copied().unwrap_or(0);
                let idf = (log_n - (df as f64 + 1.0).ln()).max(0.5);
                let w2 = idf * idf;
                for &doc_id in post {
                    *scores.entry(doc_id).or_insert(0.0) += w2;
                }
            }
        }
        let mut pairs: Vec<(u32, f64)> = scores.into_iter().collect();
        pairs.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        pairs.into_iter().take(k).map(|(id, _)| id as usize).collect()
    }

    #[inline]
    pub fn doc_contains(&self, doc_idx: usize, word: &str) -> bool {
        self.tgt_sets[doc_idx].binary_search_by(|w| w.as_str().cmp(word)).is_ok()
    }
}

/// FastIso v2.0: Zero-Training Multi-Lens Consistency & Anomaly Engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastIsoV20 {
    pub engine_version: String,
    pub base: FastIsoV12,
    pub uot: FastAlignUot,
    pub parity: ParityAndSurface,
    pub nbr: LocalNeighborIndex,
    #[serde(default)]
    pub profile: IndirectZipfSkipProfile,
    pub calibrator: GuideStarCalibrator,
}

impl FastIsoV20 {
    pub fn fit(pairs: &[ParallelPair], opts: &FitOptions) -> Self {
        let all_rows: Vec<ParallelPair> = pairs
            .iter()
            .filter(|r| !r.source.trim().is_empty() && !r.target.trim().is_empty())
            .cloned()
            .collect();

        let n = all_rows.len();
        let is_cold_start = n < 80;

        // 1. Single-pass fit of v1.2 base WITH its exact OOF calibration tuples (zero redundant IBM1 refit!)
        let mut base_opts = opts.clone();
        base_opts.version = "1.2".to_string();
        let (base, base_oof) = FastIsoV12::fit_with_oof(&all_rows, &base_opts);

        // 2. Tokenize full lexical slice (capped at <= 6000 for fast UOT fit & compact blob)
        let uot_cap = opts.max_lexical_pairs.min(6000);
        let step = if n > uot_cap && uot_cap > 0 { n as f64 / uot_cap as f64 } else { 1.0 };
        let take_n = if uot_cap > 0 { n.min(uot_cap) } else { n };

        let mut src_texts = Vec::with_capacity(take_n);
        let mut tgt_texts = Vec::with_capacity(take_n);
        let mut src_toks = Vec::with_capacity(take_n);
        let mut tgt_toks = Vec::with_capacity(take_n);
        for i in 0..take_n {
            let idx = (i as f64 * step) as usize;
            src_texts.push(all_rows[idx].source.clone());
            tgt_texts.push(all_rows[idx].target.clone());
            src_toks.push(tokenize(&all_rows[idx].source));
            tgt_toks.push(tokenize(&all_rows[idx].target));
        }

        let uot = FastAlignUot::fit(&src_toks, &tgt_toks, uot_cap);
        let parity = ParityAndSurface::fit(&src_texts, &tgt_texts, &src_toks, &tgt_toks);
        let nbr = LocalNeighborIndex::fit(&src_toks, &tgt_toks, 1000);
        let profile = IndirectZipfSkipProfile::fit(&src_toks, &tgt_toks);

        // 3. OOF Guide-Star Conformal Calibration (reuses base_oof when n >= 80, clean OOF when 16 <= n < 80!)
        let cal_rows = if opts.fit_cal && n >= 16 {
            if !base_oof.is_empty() {
                // Exclude exact calibration sources from the OOF auxiliary UOT/Parity/Nbr/Profile models
                let cal_src_set: AHashSet<&str> = base_oof.iter().map(|(p, _, _, _)| p.source.as_str()).collect();
                let mut ss_txt = Vec::new();
                let mut st_txt = Vec::new();
                let mut ss_tok = Vec::new();
                let mut st_tok = Vec::new();
                let sub_cap = 3500usize;
                let sub_avail: Vec<usize> = (0..all_rows.len())
                    .filter(|&i| !cal_src_set.contains(all_rows[i].source.as_str()))
                    .collect();
                let s_take = sub_avail.len().min(sub_cap);
                let s_step = if s_take > 0 { sub_avail.len() as f64 / s_take as f64 } else { 1.0 };
                for i in 0..s_take {
                    let idx = sub_avail[(i as f64 * s_step) as usize];
                    ss_txt.push(all_rows[idx].source.clone());
                    st_txt.push(all_rows[idx].target.clone());
                    ss_tok.push(tokenize(&all_rows[idx].source));
                    st_tok.push(tokenize(&all_rows[idx].target));
                }
                let sub_uot = FastAlignUot::fit(&ss_tok, &st_tok, sub_cap);
                let sub_par = ParityAndSurface::fit(&ss_txt, &st_txt, &ss_tok, &st_tok);
                let sub_nbr = LocalNeighborIndex::fit(&ss_tok, &st_tok, 1000);
                let sub_prof = IndirectZipfSkipProfile::fit(&ss_tok, &st_tok);

                let mut out = Vec::with_capacity(base_oof.len());
                for (pair, bd, dv, tri) in &base_oof {
                    let (lenses, _, _, _) = Self::extract_lenses_with(
                        &sub_uot, &sub_par, &sub_nbr, &sub_prof, &pair.source, &pair.target, bd, *tri,
                    );
                    out.push(CalRow { diff: *dv, lenses });
                }
                out
            } else {
                // Cold-start regime (16 <= n < 80): build fast OOF split so cold-start projects are properly calibrated!
                let cal_n = (n / 4).max(8).min(n.saturating_sub(8));
                let c_step = n as f64 / cal_n as f64;
                let mut cal_set = AHashSet::with_capacity(cal_n);
                for i in 0..cal_n {
                    cal_set.insert((i as f64 * c_step) as usize);
                }
                let mut cal_pairs = Vec::with_capacity(cal_set.len());
                let mut sub_pairs = Vec::with_capacity(n - cal_set.len());
                for (i, p) in all_rows.iter().enumerate() {
                    if cal_set.contains(&i) {
                        cal_pairs.push(p);
                    } else {
                        sub_pairs.push(p.clone());
                    }
                }
                let sub_opts = FitOptions {
                    version: "1.2".to_string(),
                    fit_cal: true,
                    max_cal: opts.max_cal,
                    index_cap: opts.index_cap,
                    max_lexical_pairs: opts.max_lexical_pairs,
                };
                let sub_base = FastIsoV12::fit(&sub_pairs, &sub_opts);
                let ss_txt: Vec<String> = sub_pairs.iter().map(|p| p.source.clone()).collect();
                let st_txt: Vec<String> = sub_pairs.iter().map(|p| p.target.clone()).collect();
                let ss_tok: Vec<Vec<String>> = ss_txt.iter().map(|s| tokenize(s)).collect();
                let st_tok: Vec<Vec<String>> = st_txt.iter().map(|t| tokenize(t)).collect();
                let sub_uot = FastAlignUot::fit(&ss_tok, &st_tok, 1000);
                let sub_par = ParityAndSurface::fit(&ss_txt, &st_txt, &ss_tok, &st_tok);
                let sub_nbr = LocalNeighborIndex::fit(&ss_tok, &st_tok, 1000);
                let sub_prof = IndirectZipfSkipProfile::fit(&ss_tok, &st_tok);

                let mut out = Vec::with_capacity(cal_pairs.len());
                for p in cal_pairs {
                    let (bd, dv, tri) = sub_base
                        .score_batch_with_diff(&p.source, &[p.target.as_str()])
                        .into_iter()
                        .next()
                        .unwrap();
                    let (lenses, _, _, _) = Self::extract_lenses_with(
                        &sub_uot, &sub_par, &sub_nbr, &sub_prof, &p.source, &p.target, &bd, tri,
                    );
                    out.push(CalRow { diff: dv, lenses });
                }
                out
            }
        } else {
            Vec::new()
        };

        let calibrator = GuideStarCalibrator::fit(cal_rows, is_cold_start);

        Self {
            engine_version: ENGINE_VERSION_V20.to_string(),
            base,
            uot,
            parity,
            nbr,
            profile,
            calibrator,
        }
    }

    pub fn rebuild_transient_indexes(&mut self) {
        self.base.rebuild_transient_indexes();
    }

    fn extract_lenses_with(
        uot: &FastAlignUot,
        parity: &ParityAndSurface,
        nbr: &LocalNeighborIndex,
        profile: &IndirectZipfSkipProfile,
        source: &str,
        candidate: &str,
        bd: &ScoreBreakdown,
        triang_score: f64,
    ) -> (
        [f64; N_LENSES],
        crate::uot::UotScore,
        crate::parity::ParitySurfaceScore,
        ZipfSkipScore,
    ) {
        let sw = tokenize(source);
        let tw = tokenize(candidate);
        let log_n = (uot.n_docs as f64 + 1.0).ln();

        let mut s_uniq: Vec<&str> = sw.iter().map(|s| s.as_str()).collect();
        s_uniq.sort_unstable();
        s_uniq.dedup();

        // Lens 2 & 3: Unbalanced Sinkhorn OT (Mass Balance + Order Continuity)
        let uot_sc = uot.score_pair(&sw, &tw);

        // Lens 4 & 6: Allosteric Parity Switches + Morphology-Safe Surface Integrity
        let par_sc = parity.score_pair(source, candidate, &sw, &tw);

        // Lens 5: Length-Normalized Dual-Neighborhood Fluent Hallucination Contrast (one-sided alarm!)
        let top_nbrs = nbr.top_neighbors(&sw, &uot.s_df, log_n, 20);
        let mut t_uniq: Vec<&str> = tw.iter().map(|s| s.as_str()).collect();
        t_uniq.sort_unstable();
        t_uniq.dedup();

        let mut alien_sum = 0.0f64;
        let mut alien_max = 0.0f64;
        let mut n_content_t = 0usize;
        for &w in &t_uniq {
            let df = uot.t_df.get(w).copied().unwrap_or(0);
            let idf = (log_n - (df as f64 + 1.0).ln()).max(0.5);
            if df >= 5 && idf >= 2.2 {
                n_content_t += 1;
                if top_nbrs.len() >= 5 && !top_nbrs.iter().any(|&id| nbr.doc_contains(id, w)) {
                    let mut max_sup = 0.0f64;
                    for &s in &s_uniq {
                        let p = uot.s_given_t.prob(w, s);
                        if p > max_sup {
                            max_sup = p;
                        }
                    }
                    let conf = uot.s_given_t.best_conf_for(w);
                    let alien = (conf - max_sup).max(0.0) * (idf / log_n.max(1.0));
                    alien_sum += alien;
                    if alien > alien_max {
                        alien_max = alien;
                    }
                }
            }
        }
        let alien_mean = alien_sum / n_content_t.max(1) as f64;
        let dual_alien = -(1.2 * alien_max + 1.5 * alien_mean);

        // Rare-Word Protection in InfoFlu: when source has a genuinely rare concept (source_max_idf >= 5.2),
        // soften raw fluency_floor so deleting a rare target word cannot improve InfoFlu!
        let flu_scale = if bd.source_max_idf >= 5.2 { 0.30 } else { 0.45 };
        let info_flu = 0.65 * bd.info_mass + flu_scale * bd.fluency_floor;

        // Lens 9: Strictly Indirect In-Language Zipfian Topography + Bayesian-Shrunk Skip-Gram C-Scores
        let zs_sc = profile.score_tokens(&sw, &tw);

        let mut lenses = [0.0f64; N_LENSES];
        lenses[LENS_GEO] = 0.5 * bd.iso_profile + 0.5 * bd.bidi_echo;
        lenses[LENS_SUB_IBM] = 0.6 * bd.lexical_cons + 0.4 * bd.entity_guard;
        lenses[LENS_UOT_MASS] = uot_sc.mass_score;
        lenses[LENS_UOT_ORDER] = uot_sc.order_score;
        lenses[LENS_PARITY] = par_sc.parity_score;
        lenses[LENS_DUAL_ALIEN] = dual_alien;
        lenses[LENS_SURFACE] = par_sc.surface_score;
        lenses[LENS_INFO_FLU] = info_flu;
        lenses[LENS_TRIANG] = triang_score;
        lenses[LENS_ZIPF_SKIP] = zs_sc.combined_score;

        (lenses, uot_sc, par_sc, zs_sc)
    }

    pub fn score_batch(&self, source: &str, candidates: &[&str]) -> Vec<ScoreBreakdown> {
        let base_bds = self.base.score_batch_with_diff(source, candidates);
        let sw = tokenize(source);

        candidates
            .iter()
            .zip(base_bds.into_iter())
            .map(|(&cand, (mut bd, dv, tri))| {
                if cand.trim().is_empty() {
                    bd.engine_version = self.engine_version.clone();
                    bd.conformal_p = Some(0.0);
                    bd.lens_z = Some(vec![-8.0; N_LENSES]);
                    return bd;
                }

                let (lenses, uot_sc, par_sc, zs_sc) = Self::extract_lenses_with(
                    &self.uot,
                    &self.parity,
                    &self.nbr,
                    &self.profile,
                    source,
                    cand,
                    &bd,
                    tri,
                );
                let cal = self.calibrator.score(&dv, &lenses, bd.total, bd.clone_penalty, bd.rep_penalty);

                let mut diags = bd.diagnostics;
                if par_sc.num_penalty > 0.5 {
                    diags.push("number or digit mismatch between source and target".to_string());
                }
                if par_sc.bleed_penalty > 0.8 {
                    if let Some(ref tok) = par_sc.worst_bleed_token {
                        diags.push(format!("untranslated source word leaked into target ('{tok}')"));
                    } else {
                        diags.push("untranslated source word leaked into target".to_string());
                    }
                }
                if par_sc.foreign_char_penalty > 0.7 {
                    diags.push("character outside project target alphabet".to_string());
                }
                if par_sc.delim_penalty > 0.8 {
                    diags.push("unmatched quote/bracket or missing terminal punctuation".to_string());
                }
                if zs_sc.zipf_topo_err > 2.8 || zs_sc.skip_cscore_drop > 2.5 {
                    diags.push("unusual word rarity or broken collocation profile relative to source".to_string());
                }
                if par_sc.typo_score > 1.5 {
                    if let Some((_, ref bad_w, ref sug)) = par_sc.worst_typo_token {
                        if !sug.is_empty() {
                            diags.push(format!("likely orthographic typo '{bad_w}' (near '{sug}')"));
                        } else {
                            diags.push(format!("likely orthographic typo '{bad_w}'"));
                        }
                    }
                }
                if par_sc.punct_penalty > 0.3 {
                    diags.push("question/exclamation punctuation polarity mismatch".to_string());
                }
                if !par_sc.parity_breaks.is_empty() && cal.lens_z[LENS_PARITY] < -1.5 {
                    let (ref s_rep, ref t_rep, _) = par_sc.parity_breaks[0];
                    diags.push(format!("polarity/function-word parity mismatch ('{s_rep}' <-> '{t_rep}')"));
                }
                if cal.lens_z[LENS_UOT_ORDER] < -2.0 {
                    diags.push("word-order inversion or argument-role swap detected".to_string());
                }
                if uot_sc.src_null_max > 0.55 {
                    if let Some(si) = uot_sc.worst_src_idx {
                        if let Some(sw_tok) = sw.get(si) {
                            diags.push(format!("possible omitted source concept '{sw_tok}'"));
                        }
                    }
                }
                if uot_sc.tgt_null_max > 0.55 {
                    let tw = tokenize(cand);
                    if let Some(ti) = uot_sc.worst_tgt_idx {
                        if let Some(tw_tok) = tw.get(ti) {
                            diags.push(format!("possible unsupported target insertion '{tw_tok}'"));
                        }
                    }
                }

                ScoreBreakdown {
                    engine_version: self.engine_version.clone(),
                    total: cal.total,
                    residual: cal.residual,
                    iso_profile: bd.iso_profile,
                    bidi_echo: bd.bidi_echo,
                    lexical_cons: cal.lens_z[LENS_UOT_MASS],
                    entity_guard: bd.entity_guard,
                    half_order: cal.lens_z[LENS_UOT_ORDER],
                    info_mass: bd.info_mass,
                    fluency_floor: bd.fluency_floor,
                    clone_penalty: bd.clone_penalty,
                    rep_penalty: bd.rep_penalty,
                    source_max_idf: bd.source_max_idf,
                    diagnostics: diags,
                    conformal_p: Some(cal.conformal_p),
                    lens_z: Some(cal.lens_z.to_vec()),
                }
            })
            .collect()
    }

    pub fn extract_glossary(&self, source: &str, opts: &GlossaryOptions) -> Vec<GlossaryHint> {
        extract_verse_glossary(&self.base, source, opts)
    }

    pub fn localize_spans(&self, source: &str, candidate: &str, max_window: usize) -> SpanAnomalyReport {
        let mut rep = localize_anomalous_spans(&self.base, source, candidate, max_window);
        rep.engine_version = self.engine_version.clone();

        let sw = tokenize(source);
        let tw = tokenize(candidate);
        let (surf_toks, _) = split_surface_spans(candidate);
        let uot_sc = self.uot.score_pair(&sw, &tw);
        let par_sc = self.parity.score_pair(source, candidate, &sw, &tw);

        for (j, &nf) in uot_sc.tgt_nulls.iter().enumerate() {
            if nf > 0.55 && j < surf_toks.len() && !rep.foreign_tokens.iter().any(|f| f.token_index == j) {
                rep.foreign_tokens.push(TokenFlag {
                    token_index: j,
                    token: surf_toks[j].clone(),
                    score: nf as f64,
                });
            }
        }
        if let Some((idx, ref bad_w, _)) = par_sc.worst_typo_token {
            if par_sc.typo_score > 1.5 && idx < surf_toks.len() && !rep.foreign_tokens.iter().any(|f| f.token_index == idx) {
                rep.foreign_tokens.push(TokenFlag {
                    token_index: idx,
                    token: bad_w.clone(),
                    score: (par_sc.typo_score / 6.0).min(1.0),
                });
            }
        }
        rep.foreign_tokens
            .sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        rep.foreign_tokens.truncate(4);

        for (i, &nf) in uot_sc.src_nulls.iter().enumerate() {
            if nf > 0.55 && i < sw.len() && !rep.missing_terms.iter().any(|m| m.source_term == sw[i]) {
                let expected = self
                    .base
                    .ibm1
                    .as_ref()
                    .and_then(|ibm| ibm.t_given_s.top_targets(&sw[i]).into_iter().find(|&(t, _)| t != "<NULL>").map(|(t, _)| t.to_string()))
                    .unwrap_or_default();
                rep.missing_terms.push(MissingTerm {
                    source_term: sw[i].clone(),
                    expected_target: expected,
                });
            }
        }
        rep.missing_terms.truncate(5);
        rep
    }

    pub fn pick_best(&self, source: &str, candidates: &[&str], opts: &PickBestOptions) -> PickBestResult {
        let mut res = pick_best(&self.base, source, candidates, opts);
        res.engine_version = self.engine_version.clone();
        if res.ranked.len() <= 1 {
            if !res.best_text.is_empty() {
                res.final_breakdown = self.score_batch(source, &[res.best_text.as_str()]).into_iter().next().unwrap();
            }
            return res;
        }

        let texts: Vec<&str> = res.ranked.iter().map(|r| r.text.as_str()).collect();
        let bds2 = self.score_batch(source, &texts);
        let k = res.ranked.len();
        let iso0: Vec<f64> = bds2.iter().map(|b| b.total).collect();
        let mbr0: Vec<f64> = res.ranked.iter().map(|r| r.mbr_score).collect();

        let iso_mu = iso0.iter().sum::<f64>() / k as f64;
        let iso_sd = (iso0.iter().map(|&x| (x - iso_mu).powi(2)).sum::<f64>() / k as f64).sqrt() + 1e-6;
        let mbr_mu = mbr0.iter().sum::<f64>() / k as f64;
        let mbr_sd = (mbr0.iter().map(|&x| (x - mbr_mu).powi(2)).sum::<f64>() / k as f64).sqrt() + 1e-6;
        let w_iso = opts.iso_weight.clamp(0.0, 1.0);

        for (i, r) in res.ranked.iter_mut().enumerate() {
            r.combined_score = w_iso * ((iso0[i] - iso_mu) / iso_sd) + (1.0 - w_iso) * ((mbr0[i] - mbr_mu) / mbr_sd);
            r.breakdown = bds2[i].clone();
        }
        res.ranked.sort_by(|a, b| {
            b.combined_score
                .partial_cmp(&a.combined_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let top = &res.ranked[0];
        if res.edits_applied > 0 {
            let edited_bd = self.score_batch(source, &[res.best_text.as_str()]).into_iter().next().unwrap();
            if edited_bd.total >= top.breakdown.total - 0.05 {
                res.final_breakdown = edited_bd;
                return res;
            }
        }
        res.best_index = top.index;
        res.best_text = top.text.clone();
        res.final_breakdown = top.breakdown.clone();
        res.edits_applied = 0;
        res
    }

    pub fn scan_passage_drift(&self, sources: &[&str], targets: &[&str]) -> PassageDriftReport {
        let mut rep = scan_passage_drift(&self.base, sources, targets);
        rep.engine_version = self.engine_version.clone();
        let n = sources.len().min(targets.len());
        if n > 0 {
            let v_scores: Vec<f64> = (0..n)
                .map(|i| self.score_batch(sources[i], &[targets[i]])[0].residual)
                .collect();

            // Multi-scale context shunting (W=1 isolated vs W=3 immediate context) + boundary-shift disentanglement
            let mut shunted = Vec::with_capacity(n);
            let mut boundary_shifts = Vec::new();
            for i in 0..n {
                let lo = i.saturating_sub(1);
                let hi = (i + 2).min(n);
                let s3 = if hi - lo >= 2 {
                    let ws = sources[lo..hi].join(" ");
                    let wt = targets[lo..hi].join(" ");
                    self.score_batch(&ws, &[wt.as_str()])[0].residual
                } else {
                    v_scores[i]
                };
                shunted.push(0.72 * v_scores[i] + 0.28 * s3);
                if v_scores[i] < -1.5 && s3 > v_scores[i] + 0.85 && s3 > -0.8 {
                    boundary_shifts.push(i);
                }
            }

            // Strictly in-language local relational matrix M^S vs M^T over sliding window ±2 + adjacent context bleed
            let vs_rows: Vec<_> = sources[..n].iter().map(|&s| self.base.vec_s.transform_one(s)).collect();
            let vt_rows: Vec<_> = targets[..n].iter().map(|&t| self.base.vec_t.transform_one(t)).collect();
            let mut bleed_scores = vec![0.0f64; n];
            let mut mat_div = vec![0.0f64; n];
            for i in 0..n {
                let lo = i.saturating_sub(2);
                let hi = (i + 3).min(n);
                let mut max_bleed = 0.0f64;
                let mut div_sum = 0.0f64;
                let mut cnt = 0usize;
                for j in lo..hi {
                    if j == i {
                        continue;
                    }
                    let sim_s = TfidfMatrix::dot_sparse(&vs_rows[i], &vs_rows[j]);
                    let sim_t = TfidfMatrix::dot_sparse(&vt_rows[i], &vt_rows[j]);
                    if i.abs_diff(j) == 1 {
                        let b = (sim_t - sim_s).max(0.0);
                        if b > max_bleed {
                            max_bleed = b;
                        }
                    }
                    div_sum += (sim_t - sim_s).abs();
                    cnt += 1;
                }
                bleed_scores[i] = max_bleed;
                mat_div[i] = if cnt > 0 { div_sum / cnt as f64 } else { 0.0 };
            }

            // Sliding-window (±5) in-language Zipfian burstiness divergence
            let burst_div = self.profile.passage_burstiness_divergence(sources, targets, 5);

            rep.mean_verse_iso = v_scores.iter().sum::<f64>() / n as f64;
            rep.verse_iso_scores = v_scores;
            rep.shunted_verse_scores = Some(shunted);
            rep.context_bleed_scores = Some(bleed_scores);
            rep.local_matrix_divergence = Some(mat_div);
            rep.burstiness_divergence = Some(burst_div);
            rep.boundary_shift_indices = Some(boundary_shifts);
        }
        rep
    }
}

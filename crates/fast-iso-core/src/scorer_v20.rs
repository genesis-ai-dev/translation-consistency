use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};

use crate::bleu::BleuAnchorBank;
use crate::conformal::{
    CalRow, GuideStarCalibrator, LENS_BLEU_RANK, LENS_DUAL_ALIEN, LENS_GEO, LENS_INFO_FLU,
    LENS_PARITY, LENS_SUB_IBM, LENS_SURFACE, LENS_TRIANG, LENS_UOT_MASS, LENS_UOT_ORDER,
    LENS_ZIPF_SKIP, N_LENSES,
};
use crate::lm::{FastBidiWordLM, FastChar4LM};
use crate::parity::ParityAndSurface;
use crate::profile::{IndirectZipfSkipProfile, PassageMacroCal, ZipfSkipScore};
use crate::scorer_v12::{FastIsoV12, FitOptions, ParallelPair, ScoreBreakdown};
use crate::span::{
    extract_verse_glossary, pick_best, scan_passage_drift,
    GlossaryHint, GlossaryOptions, GlossaryTarget, MissingTerm, PassageDriftReport,
    PickBestOptions, PickBestResult, SpanAnomalyReport, TokenFlag,
};
use crate::text::{
    casefold, morph_views, reconstruct_spans, split_surface_spans, tokenize, unique_ordered,
    word_morph_views_universal,
};
use crate::tfidf::TfidfMatrix;
use crate::uot::FastAlignUot;

pub const ENGINE_VERSION_V20: &str = "2.3.0";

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
    #[serde(default)]
    pub bleu: BleuAnchorBank,
    #[serde(default)]
    pub macro_cal: PassageMacroCal,
    pub calibrator: GuideStarCalibrator,
    /// Corpus-calibrated in-vocab word-LM seam mean/SD (replaces sentence-internal z-scoring).
    #[serde(default)]
    pub wlm_seam_mu: f64,
    #[serde(default)]
    pub wlm_seam_sd: f64,
    /// Corpus-calibrated per-token char-4-gram max_win4_bpc mean/SD for script-blind orthographic checks.
    #[serde(default)]
    pub tok_bpc_mu: f64,
    #[serde(default)]
    pub tok_bpc_sd: f64,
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

        // Build BleuAnchorBank over the exact same index_cap rows backing `base.vec_s`
        let idx_rows: Vec<&ParallelPair> = match opts.index_cap {
            Some(cap) if n > cap && cap > 0 => {
                let idx_step = n as f64 / cap as f64;
                (0..cap).map(|i| &all_rows[(i as f64 * idx_step) as usize]).collect()
            }
            _ => all_rows.iter().collect(),
        };
        let bleu_s_toks: Vec<Vec<String>> = idx_rows.iter().map(|r| tokenize(&r.source)).collect();
        let bleu_t_toks: Vec<Vec<String>> = idx_rows.iter().map(|r| tokenize(&r.target)).collect();
        let bleu = BleuAnchorBank::fit(&bleu_s_toks, &bleu_t_toks);

        // 3. OOF Guide-Star Conformal Calibration (reuses base_oof when n >= 80, clean OOF when 16 <= n < 80!)
        let cal_rows = if opts.fit_cal && n >= 16 {
            if !base_oof.is_empty() {
                // Exclude exact calibration sources from the OOF auxiliary UOT/Parity/Nbr/Profile models & BLEU anchors
                let cal_src_set: AHashSet<&str> = base_oof.iter().map(|(p, _, _, _)| p.source.as_str()).collect();
                let cal_idx_set: AHashSet<usize> = idx_rows
                    .iter()
                    .enumerate()
                    .filter(|(_, r)| cal_src_set.contains(r.source.as_str()))
                    .map(|(i, _)| i)
                    .collect();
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
                    let anchors = base.select_s_anchors(&pair.source, 14, 8, Some(&cal_idx_set));
                    let sw = tokenize(&pair.source);
                    let tw = tokenize(&pair.target);
                    let bleu_sc = bleu.score_with_anchors(&sw, &tw, &anchors);
                    let (lenses, _, _, _) = Self::extract_lenses_with(
                        &sub_uot, &sub_par, &sub_nbr, &sub_prof, &pair.source, &pair.target, bd, *tri, bleu_sc,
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
                let sub_bleu = BleuAnchorBank::fit(&ss_tok, &st_tok);

                let mut out = Vec::with_capacity(cal_pairs.len());
                for p in cal_pairs {
                    let (bd, dv, tri) = sub_base
                        .score_batch_with_diff(&p.source, &[p.target.as_str()])
                        .into_iter()
                        .next()
                        .unwrap();
                    let anchors = sub_base.select_s_anchors(&p.source, 14, 8, None);
                    let sw = tokenize(&p.source);
                    let tw = tokenize(&p.target);
                    let bleu_sc = sub_bleu.score_with_anchors(&sw, &tw, &anchors);
                    let (lenses, _, _, _) = Self::extract_lenses_with(
                        &sub_uot, &sub_par, &sub_nbr, &sub_prof, &p.source, &p.target, &bd, tri, bleu_sc,
                    );
                    out.push(CalRow { diff: dv, lenses });
                }
                out
            }
        } else {
            Vec::new()
        };

        let calibrator = GuideStarCalibrator::fit(cal_rows, is_cold_start);
        let ordered_refs: Vec<(&str, &str)> = all_rows
            .iter()
            .map(|r| (r.source.as_str(), r.target.as_str()))
            .collect();
        let macro_cal = PassageMacroCal::fit(&ordered_refs, &profile, &base.src_clm, &base.tgt_clm);

        // 4. Strictly OUT-OF-FOLD in-vocab seam & OOV per-token char-4-gram BPC baselines
        // (avoids in-sample overfitting where unseen bigrams / novel OOV words looked like z=5..8 spikes!)
        let stat_n = tgt_toks.len().min(400);
        let stat_step = if stat_n > 0 { tgt_toks.len() as f64 / stat_n as f64 } else { 1.0 };
        let mut tr_toks: Vec<Vec<String>> = Vec::with_capacity(stat_n);
        let mut tr_txts: Vec<String> = Vec::with_capacity(stat_n);
        let mut ho_toks: Vec<Vec<String>> = Vec::with_capacity(stat_n / 4 + 1);
        for i in 0..stat_n {
            let idx = (i as f64 * stat_step) as usize;
            if i % 5 == 0 {
                ho_toks.push(tgt_toks[idx].clone());
            } else {
                tr_toks.push(tgt_toks[idx].clone());
                tr_txts.push(tgt_texts[idx].clone());
            }
        }
        let mut seam_vals: Vec<f64> = Vec::with_capacity(ho_toks.len() * 8);
        let mut oov_bpc_vals: Vec<f64> = Vec::with_capacity(ho_toks.len() * 4);
        let mut all_bpc_vals: Vec<f64> = Vec::with_capacity(ho_toks.len() * 8);
        if tr_toks.len() >= 12 && !ho_toks.is_empty() {
            let oof_wlm = FastBidiWordLM::fit(&tr_toks);
            let oof_clm = FastChar4LM::fit(&tr_txts, 400);
            let mut tr_df: AHashMap<&str, u32> = AHashMap::new();
            for doc in &tr_toks {
                let mut seen: AHashSet<&str> = AHashSet::new();
                for w in doc {
                    if seen.insert(w.as_str()) {
                        *tr_df.entry(w.as_str()).or_insert(0) += 1;
                    }
                }
            }
            for tw in &ho_toks {
                if tw.len() >= 2 {
                    let seams = oof_wlm.seam_surprisals(tw);
                    for (ti, w) in tw.iter().enumerate() {
                        let df_w = tr_df.get(w.as_str()).copied().unwrap_or(0);
                        if df_w >= 2 {
                            let prev_iv = ti > 0 && tr_df.get(tw[ti - 1].as_str()).copied().unwrap_or(0) >= 2;
                            let next_iv = ti + 1 < tw.len() && tr_df.get(tw[ti + 1].as_str()).copied().unwrap_or(0) >= 2;
                            if prev_iv || next_iv {
                                seam_vals.push(0.5 * (seams[ti] + seams[ti + 1]));
                            }
                        }
                        if w.chars().count() >= 4 && !w.chars().all(|c| c.is_numeric()) {
                            let (_, w4) = oof_clm.score_single_token(w);
                            all_bpc_vals.push(w4);
                            if df_w == 0 {
                                oov_bpc_vals.push(w4);
                            }
                        }
                    }
                }
            }
        }
        let (wlm_seam_mu, wlm_seam_sd) = if seam_vals.len() >= 10 {
            let mu = seam_vals.iter().sum::<f64>() / seam_vals.len() as f64;
            let sd = (seam_vals.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / seam_vals.len() as f64)
                .sqrt()
                .max(1.2);
            (mu, sd)
        } else {
            (9.5, 2.2)
        };
        let bpc_ref = if oov_bpc_vals.len() >= 10 { &oov_bpc_vals } else { &all_bpc_vals };
        let (tok_bpc_mu, tok_bpc_sd) = if bpc_ref.len() >= 10 {
            let mu = bpc_ref.iter().sum::<f64>() / bpc_ref.len() as f64;
            let sd = (bpc_ref.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / bpc_ref.len() as f64)
                .sqrt()
                .max(0.85);
            (mu, sd)
        } else {
            (4.8, 1.3)
        };

        Self {
            engine_version: ENGINE_VERSION_V20.to_string(),
            base,
            uot,
            parity,
            nbr,
            profile,
            bleu,
            macro_cal,
            calibrator,
            wlm_seam_mu,
            wlm_seam_sd,
            tok_bpc_mu,
            tok_bpc_sd,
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
        bleu_rank_score: f64,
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
        lenses[LENS_BLEU_RANK] = bleu_rank_score;

        (lenses, uot_sc, par_sc, zs_sc)
    }

    pub fn score_batch(&self, source: &str, candidates: &[&str]) -> Vec<ScoreBreakdown> {
        let base_bds = self.base.score_batch_with_diff(source, candidates);
        let sw = tokenize(source);
        let bleu_anchors = self.base.select_s_anchors(source, 14, 8, None);
        let bleu_src_vec = self.bleu.source_profile(&sw, &bleu_anchors);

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

                let tw = tokenize(cand);
                let bleu_sc = self
                    .bleu
                    .score_candidate_with_source_vec(&tw, &bleu_anchors, &bleu_src_vec);
                let (lenses, uot_sc, par_sc, zs_sc) = Self::extract_lenses_with(
                    &self.uot,
                    &self.parity,
                    &self.nbr,
                    &self.profile,
                    source,
                    cand,
                    &bd,
                    tri,
                    bleu_sc,
                );
                let cal = self.calibrator.score(&dv, &lenses, bd.total, bd.clone_penalty, bd.rep_penalty);

                // Filter out stale v1.2 fluency diagnostic on healthy v2.0 cells (v1.2 raw wlm_mean flags normal OOV words)
                let mut diags: Vec<String> = bd
                    .diagnostics
                    .into_iter()
                    .filter(|d| {
                        if d == "unnatural word order or spelling for this project" {
                            cal.residual < -0.8
                                && (cal.lens_z[LENS_INFO_FLU] < -1.8
                                    || cal.lens_z[LENS_SURFACE] < -1.8
                                    || cal.lens_z[LENS_ZIPF_SKIP] < -2.2)
                        } else {
                            true
                        }
                    })
                    .collect();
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
                if par_sc.foreign_char_penalty > 0.7 || !par_sc.foreign_script_tokens.is_empty() {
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
                let log_n_uot = (self.uot.n_docs as f64 + 1.0).ln();
                if uot_sc.src_null_max > 0.55 {
                    if let Some(si) = uot_sc.worst_src_idx {
                        if let Some(sw_tok) = sw.get(si) {
                            let sdf = self.uot.s_df.get(sw_tok.as_str()).copied().unwrap_or(0);
                            let sidf = (log_n_uot - (sdf as f64 + 1.0).ln()).max(0.5);
                            if sdf >= 5 && sidf >= 2.2 && (sdf as f64 / self.uot.n_docs.max(1) as f64) <= 0.16 {
                                diags.push(format!("possible omitted source concept '{sw_tok}'"));
                            }
                        }
                    }
                }
                if uot_sc.tgt_null_max > 0.55 {
                    let tw = tokenize(cand);
                    if let Some(ti) = uot_sc.worst_tgt_idx {
                        if let Some(tw_tok) = tw.get(ti) {
                            let tdf = self.uot.t_df.get(tw_tok.as_str()).copied().unwrap_or(0);
                            let tidf = (log_n_uot - (tdf as f64 + 1.0).ln()).max(0.5);
                            if tdf >= 5 && tidf >= 2.2 && (tdf as f64 / self.uot.n_docs.max(1) as f64) <= 0.16 {
                                diags.push(format!("possible unsupported target insertion '{tw_tok}'"));
                            }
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
        let mut hints = extract_verse_glossary(&self.base, source, opts);
        let mut covered: AHashSet<String> = hints.iter().map(|h| h.source_term.clone()).collect();

        // Universal morphology-aware glossary fallback (works across inflected & agglutinative sources
        // AND small cold-start corpora where IBM1 is not yet active!)
        let log_n = (self.uot.n_docs as f64 + 1.0).ln();
        let max_fn_df = ((0.18 * self.uot.n_docs as f64) as u32).max(6);
        let st = unique_ordered(&tokenize(source));
        let mut extra = Vec::new();

        for s in st {
            if covered.contains(&s) || s.chars().count() < 3 {
                continue;
            }
            if let Some(locked_t) = opts.passage_locks.get(&s) {
                covered.insert(s.clone());
                extra.push(GlossaryHint {
                    source_term: s,
                    targets: vec![GlossaryTarget {
                        term: locked_t.clone(),
                        prob: 0.99,
                    }],
                    idf: 9.9,
                    locked: true,
                });
                continue;
            }
            let exact_df = self.uot.s_df.get(s.as_str()).copied().unwrap_or(0);
            if exact_df > max_fn_df {
                continue;
            }

            // 1. Exact UOT FastAlign lookup (active even when n < 80!)
            let mut scored: Vec<(String, f64, f64)> = Vec::new();
            if exact_df >= opts.min_df {
                if let Some(&sid) = self.uot.t_given_s.src_vocab.get(s.as_str()) {
                    let t_words_lookup = &self.uot.t_given_s.tgt_vocab;
                    let row = &self.uot.t_given_s.rows[sid as usize];
                    if !row.is_empty() {
                        // Invert tid -> word only for matched IDs in this small row (<= 12 entries)
                        let row_tids: AHashMap<u32, f64> = row.iter().map(|&(tid, pr)| (tid, pr as f64)).collect();
                        for (tw, &tid) in t_words_lookup {
                            if let Some(&p_ts) = row_tids.get(&tid) {
                                if p_ts < opts.min_prob {
                                    continue;
                                }
                                let tdf = self.uot.t_df.get(tw.as_str()).copied().unwrap_or(0);
                                if tdf > max_fn_df || tw.chars().count() < 2 {
                                    continue;
                                }
                                let p_st = self.uot.s_given_t.prob(tw, &s);
                                let mut_conf = (p_ts * p_st.max(0.05)).sqrt();
                                if mut_conf >= 0.22 {
                                    scored.push((tw.clone(), p_ts, mut_conf));
                                }
                            }
                        }
                    }
                }
            }

            // 2. Universal morphological stem fallback (catches Greek θεόν/θεὸς via θεοῦ, Hebrew ויאמר via אמר, etc.)
            if scored.is_empty() {
                let s_views = word_morph_views_universal(&s);
                let mut best_cand: AHashMap<String, f64> = AHashMap::new();
                for sv in &s_views {
                    // Prefer specific 4-char or 3-char stems; check aligned target stems and resolve to top surface word
                    if let Some(&sid) = self.uot.stem_t_given_s.src_vocab.get(sv.as_str()) {
                        let row = &self.uot.stem_t_given_s.rows[sid as usize];
                        if row.is_empty() {
                            continue;
                        }
                        let mut top_tvs: Vec<(u32, f64)> = row.iter().map(|&(tid, p)| (tid, p as f64)).filter(|&(_, p)| p >= 0.25).collect();
                        top_tvs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                        top_tvs.truncate(2);
                        if top_tvs.is_empty() {
                            continue;
                        }
                        let rev = self.uot.stem_s_given_t.as_ref();
                        for (tv_str, &tv_id) in &self.uot.stem_t_given_s.tgt_vocab {
                            if let Some(&(_, p_ts)) = top_tvs.iter().find(|&&(tid, _)| tid == tv_id) {
                                let p_st = rev.map(|r| r.prob(tv_str, sv)).unwrap_or(0.15);
                                let conf = (p_ts * p_st.max(0.08)).sqrt();
                                if conf >= 0.28 {
                                    // Map stem back to the highest-df attested target surface word sharing this view
                                    let mut best_w: Option<(&str, u32)> = None;
                                    for (tw, &tdf) in &self.uot.t_df {
                                        if tdf < opts.min_df || tdf > max_fn_df || tw.chars().count() < 3 {
                                            continue;
                                        }
                                        if word_morph_views_universal(tw).iter().any(|v| v == tv_str) {
                                            if best_w.map(|(_, bd)| tdf > bd).unwrap_or(true) {
                                                best_w = Some((tw.as_str(), tdf));
                                            }
                                        }
                                    }
                                    if let Some((w_best, _)) = best_w {
                                        let entry = best_cand.entry(w_best.to_string()).or_insert(0.0);
                                        if conf > *entry {
                                            *entry = conf;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for (w, conf) in best_cand {
                    scored.push((w, conf, conf));
                }
            }

            if scored.is_empty() {
                continue;
            }
            scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
            let top2: Vec<GlossaryTarget> = scored
                .into_iter()
                .take(2)
                .map(|(term, p, _)| GlossaryTarget {
                    term,
                    prob: (p * 100.0).round() / 100.0,
                })
                .collect();
            let idf = (log_n - (exact_df as f64 + 1.0).ln()).max(1.0);
            covered.insert(s.clone());
            extra.push(GlossaryHint {
                source_term: s,
                targets: top2,
                idf,
                locked: false,
            });
        }

        hints.extend(extra);
        hints.sort_by(|a, b| {
            b.locked.cmp(&a.locked).then_with(|| {
                let sa = a.idf * a.targets.first().map(|t| t.prob).unwrap_or(0.0);
                let sb = b.idf * b.targets.first().map(|t| t.prob).unwrap_or(0.0);
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
            })
        });
        hints.truncate(opts.max_terms);
        hints
    }

    /// Trust-calibrated, universal morphology-safe, zero-cascade span anomaly localizer (v2.0+).
    pub fn localize_spans(&self, source: &str, candidate: &str, max_window: usize) -> SpanAnomalyReport {
        let (surf_toks, seps) = split_surface_spans(candidate);
        let n = surf_toks.len();
        let bd0 = self.score_batch(source, &[candidate]).into_iter().next().unwrap();

        if n == 0 {
            return SpanAnomalyReport {
                engine_version: self.engine_version.clone(),
                base_score: bd0.total,
                worst_span_idx: None,
                worst_span_text: String::new(),
                worst_span_gain: 0.0,
                masked_template: candidate.to_string(),
                safe_masked_template: None,
                missing_terms: Vec::new(),
                foreign_tokens: Vec::new(),
                seam_spikes: Vec::new(),
            };
        }

        let sw = tokenize(source);
        let tw = tokenize(candidate);
        let uot_sc = self.uot.score_pair(&sw, &tw);
        let par_sc = self.parity.score_pair(source, candidate, &sw, &tw);

        let conf_p = bd0.conformal_p.unwrap_or(0.5);
        let mut foreign_tokens: Vec<TokenFlag> = Vec::new();
        let mut tier1_indices: AHashSet<usize> = AHashSet::new();

        let push_flag = |list: &mut Vec<TokenFlag>, idx: usize, score: f64, reason: String| {
            if idx >= surf_toks.len() {
                return;
            }
            if let Some(existing) = list.iter_mut().find(|f| f.token_index == idx) {
                if score > existing.score {
                    existing.score = score;
                    existing.reason = Some(reason);
                }
            } else {
                list.push(TokenFlag {
                    token_index: idx,
                    token: surf_toks[idx].clone(),
                    score,
                    reason: Some(reason),
                });
            }
        };

        // --- Tier 1: High-precision deterministic surface defects (always valid even on borderline cells) ---
        for &(idx, _, sc) in &par_sc.foreign_script_tokens {
            tier1_indices.insert(idx);
            push_flag(&mut foreign_tokens, idx, sc, "foreign script character".to_string());
        }
        for &(idx, _, sc) in &par_sc.bleed_tokens {
            tier1_indices.insert(idx);
            push_flag(&mut foreign_tokens, idx, sc, "untranslated source word".to_string());
        }
        for &(idx, _, sc) in &par_sc.bad_number_tokens {
            tier1_indices.insert(idx);
            push_flag(&mut foreign_tokens, idx, sc, "number mismatch with source".to_string());
        }
        for (idx, _, sug, sc) in &par_sc.typo_tokens {
            if *sc >= 1.79 {
                tier1_indices.insert(*idx);
                let reason = if !sug.is_empty() {
                    format!("likely typo (near '{sug}')")
                } else {
                    "likely orthographic typo".to_string()
                };
                push_flag(&mut foreign_tokens, *idx, (*sc / 5.0).clamp(0.55, 0.96), reason);
            }
        }
        // Repetition 3-gram loop tokens when target repeats a 3-gram more than source
        if bd0.rep_penalty < -0.4 && tw.len() >= 6 {
            let mut s_tri: AHashMap<(&str, &str, &str), usize> = AHashMap::new();
            for w in sw.windows(3) {
                *s_tri.entry((w[0].as_str(), w[1].as_str(), w[2].as_str())).or_insert(0) += 1;
            }
            let s_cap = s_tri.values().copied().max().unwrap_or(1).max(1);
            let mut t_seen: AHashMap<(&str, &str, &str), usize> = AHashMap::new();
            for (i, w) in tw.windows(3).enumerate() {
                let key = (w[0].as_str(), w[1].as_str(), w[2].as_str());
                let c = t_seen.entry(key).or_insert(0);
                *c += 1;
                if *c > s_cap {
                    for k in i..(i + 3).min(surf_toks.len()) {
                        tier1_indices.insert(k);
                        push_flag(&mut foreign_tokens, k, 0.85, "repeated phrase".to_string());
                    }
                }
            }
        }

        let has_tier1 = !tier1_indices.is_empty();
        // Genuine tail anomaly gate (~5-8% tail, not 20% normal variance!)
        let cell_anomalous = bd0.residual < -1.55 || (conf_p < 0.08 && bd0.residual < -0.95) || has_tier1;

        // --- Tier 2: Universal morphology-safe lexical hallucination guard ---
        // Zipfian content-word gate + Bayesian shrinkage (df/(df+6)) + universal subword & neighborhood support.
        let n_docs = self.uot.n_docs.max(1);
        let log_n = (n_docs as f64 + 1.0).ln();
        let s_uniq = unique_ordered(&sw);
        let s_aug_v12 = unique_ordered(&morph_views(&s_uniq));
        let fg_thr = if cell_anomalous { 0.38 } else { 0.48 };

        for (i, tw_cf) in tw.iter().enumerate() {
            if tier1_indices.contains(&i) || i >= surf_toks.len() {
                continue;
            }
            if tw_cf.chars().count() < 3 || tw_cf.chars().all(|c| c.is_numeric()) {
                continue;
            }
            let df = self.uot.t_df.get(tw_cf.as_str()).copied().unwrap_or(0);
            if df < 5 {
                continue;
            }
            let df_rate = df as f64 / n_docs as f64;
            let idf = (log_n - (df as f64 + 1.0).ln()).max(0.5);
            // Universal Zipfian function-word guard (blocks grammatical glue like "the/and/is/of" in any language
            // while still allowing high-specificity entity swaps like "Yōḥānnān" / "Moses"!)
            if df_rate > 0.25 || idf < 1.45 {
                continue;
            }

            let mut conf = self.uot.s_given_t.best_conf_for(tw_cf);
            let mut have = self.uot.max_morph_support_for_target(tw_cf, &s_uniq);

            if let Some(ref ibm) = self.base.ibm1 {
                let ibm_conf = ibm.s_given_t.best_conf_for(tw_cf);
                if ibm_conf > conf {
                    conf = ibm_conf;
                }
                if let Some((_, row)) = ibm.s_given_t.get_row(tw_cf) {
                    for s in &s_uniq {
                        let p = ibm.s_given_t.lookup_in_row(row, s.as_str());
                        if p > have {
                            have = p;
                        }
                    }
                }
                if let Some((_, ss_row)) = ibm.ss_given_t.get_row(tw_cf) {
                    for sa in &s_aug_v12 {
                        let p = ibm.ss_given_t.lookup_in_row(ss_row, sa.as_str());
                        if p > have {
                            have = p;
                        }
                    }
                }
            }

            // UOT competitive alignment support: if Sinkhorn OT cleanly aligned token `i` to the source,
            // credit its matched transport mass so inflected/contextually-aligned words aren't falsely flagged.
            if i < uot_sc.tgt_nulls.len() {
                let uot_conf = self.uot.s_given_t.best_conf_for(tw_cf);
                if uot_conf >= 0.20 {
                    let nf = uot_sc.tgt_nulls[i] as f64;
                    let matched_frac = (1.0 - nf / uot_conf.max(1e-6)).clamp(0.0, 1.0);
                    let uot_sup = matched_frac * uot_conf * 0.85;
                    if uot_sup > have {
                        have = uot_sup;
                    }
                }
            }

            // Bayesian shrinkage prevents small-N accidental accusations (df=5 -> 5/11 = 0.45, df=30 -> 30/36 = 0.83)
            let shrink = (df as f64) / (df as f64 + 6.0);
            let conf_eff = conf * shrink;
            let fg = conf_eff - have;
            if fg > fg_thr {
                push_flag(
                    &mut foreign_tokens,
                    i,
                    fg.min(0.95),
                    "unsupported term for this source".to_string(),
                );
            }
        }

        foreign_tokens.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        foreign_tokens.truncate(4);

        // --- Tier 3: Corpus-calibrated seam spikes (NO sentence-internal z-scoring, NO OOV penalty!) ---
        let mut seam_spikes: Vec<TokenFlag> = Vec::new();
        let w_toks_cf: Vec<String> = surf_toks.iter().map(|t| casefold(t)).collect();

        if cell_anomalous && n >= 3 {
            let seams = self.base.tgt_wlm.seam_surprisals(&w_toks_cf);
            let seam_mu = if self.wlm_seam_mu > 0.1 { self.wlm_seam_mu } else { 7.5 };
            let seam_sd = if self.wlm_seam_sd > 0.1 { self.wlm_seam_sd } else { 2.0 };
            for i in 0..n {
                if tier1_indices.contains(&i) {
                    continue;
                }
                // Only flag word-LM seam spikes on IN-VOCABULARY words (df >= 2) adjacent to an in-vocab word
                let df_i = self.parity.t_df.get(w_toks_cf[i].as_str()).copied().unwrap_or(0);
                if df_i < 2 {
                    continue;
                }
                let prev_iv = i > 0 && self.parity.t_df.get(w_toks_cf[i - 1].as_str()).copied().unwrap_or(0) >= 2;
                let next_iv = i + 1 < n && self.parity.t_df.get(w_toks_cf[i + 1].as_str()).copied().unwrap_or(0) >= 2;
                if !prev_iv && !next_iv {
                    continue;
                }
                let s = 0.5 * (seams[i] + seams[i + 1]);
                let z = (s - seam_mu) / seam_sd;
                if z >= 3.0 {
                    seam_spikes.push(TokenFlag {
                        token_index: i,
                        token: surf_toks[i].clone(),
                        score: z,
                        reason: Some("unusual word sequence".to_string()),
                    });
                }
            }
        }

        // Script-blind orthographic char-4-gram anomaly for OOV tokens (calibrated against OOF OOV distribution,
        // so normal novel words like "Shelters" or "errandgast" sit around z~0 while garbled edits spike!)
        if self.tok_bpc_sd > 0.1 && self.uot.n_docs >= 40 {
            for i in 0..n {
                if tier1_indices.contains(&i) || foreign_tokens.iter().any(|f| f.token_index == i) {
                    continue;
                }
                let w = &w_toks_cf[i];
                if w.chars().count() < 4 || w.chars().all(|c| c.is_numeric()) {
                    continue;
                }
                if self.parity.t_df.contains_key(w.as_str()) {
                    continue;
                }
                let (_, w4) = self.base.tgt_clm.score_single_token(w);
                let z_bpc = (w4 - self.tok_bpc_mu) / self.tok_bpc_sd;
                if z_bpc >= 3.4 {
                    seam_spikes.push(TokenFlag {
                        token_index: i,
                        token: surf_toks[i].clone(),
                        score: z_bpc,
                        reason: Some("unusual spelling for this script".to_string()),
                    });
                }
            }
        }
        seam_spikes.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
        seam_spikes.truncate(3);

        // --- Tier 4: Zero-cascade, rare-word-safe LOSO worstSpan (ONLY on genuinely anomalous cells!) ---
        let mut worst_span_idx: Option<(usize, usize)> = None;
        let mut worst_span_text = String::new();
        let mut worst_span_gain = 0.0f64;
        let mut masked_template = candidate.to_string();

        if cell_anomalous && n >= 4 && max_window >= 1 {
            let mut windows: Vec<(usize, usize)> = Vec::new();
            let mut variants: Vec<String> = Vec::new();

            let is_protected_novel = |a: usize, b: usize| -> bool {
                if bd0.source_max_idf < 4.2 {
                    return false;
                }
                // If every token in the window is OOV and has NO deterministic surface defect,
                // never advise deleting a novel translation of a novel source concept!
                (a..b).all(|k| {
                    !tier1_indices.contains(&k)
                        && !self.parity.t_df.contains_key(w_toks_cf[k].as_str())
                        && !seam_spikes.iter().any(|sp| sp.token_index == k)
                })
            };

            let max_single = n.min(32);
            let single_step = if n > max_single { n as f64 / max_single as f64 } else { 1.0 };
            for si in 0..max_single {
                let i = (si as f64 * single_step) as usize;
                if is_protected_novel(i, i + 1) {
                    continue;
                }
                windows.push((i, i + 1));
                let mut vt = Vec::with_capacity(n - 1);
                vt.extend_from_slice(&surf_toks[..i]);
                vt.extend_from_slice(&surf_toks[i + 1..]);
                let mut vs = Vec::with_capacity(n);
                vs.extend_from_slice(&seps[..i]);
                vs.push(if i > 0 { seps[i].clone() } else { String::new() });
                vs.extend_from_slice(&seps[i + 2..]);
                variants.push(reconstruct_spans(&vt, &vs));
            }
            if max_window >= 2 && (6..=20).contains(&n) {
                for i in 0..(n - 1) {
                    if is_protected_novel(i, i + 2) {
                        continue;
                    }
                    windows.push((i, i + 2));
                    let mut vt = Vec::with_capacity(n - 2);
                    vt.extend_from_slice(&surf_toks[..i]);
                    vt.extend_from_slice(&surf_toks[i + 2..]);
                    let mut vs = Vec::with_capacity(n - 1);
                    vs.extend_from_slice(&seps[..i]);
                    vs.push(if i > 0 { seps[i].clone() } else { String::new() });
                    vs.extend_from_slice(&seps[i + 3..]);
                    variants.push(reconstruct_spans(&vt, &vs));
                }
            }

            if !variants.is_empty() {
                let var_refs: Vec<&str> = variants.iter().map(|s| s.as_str()).collect();
                let bds = self.score_batch(source, &var_refs);
                let mut best_gain = 0.0f64;
                let mut best_win: Option<(usize, usize)> = None;

                for (idx_w, &(a, b)) in windows.iter().enumerate() {
                    let bd = &bds[idx_w];
                    let d_res = bd.residual - bd0.residual;
                    let d_tot = bd.total - bd0.total;
                    let hits_t1 = (a..b).any(|k| tier1_indices.contains(&k));
                    let req_res = if hits_t1 { 0.25 } else { 0.55 };
                    let req_tot = if hits_t1 { 0.15 } else { 0.35 };
                    if d_res >= req_res && d_tot >= req_tot {
                        let eff = d_res - if b - a == 2 { 0.08 } else { 0.0 };
                        if eff > best_gain {
                            best_gain = eff;
                            best_win = Some((a, b));
                        }
                    }
                }

                if let Some((a, b)) = best_win {
                    worst_span_idx = Some((a, b));
                    worst_span_gain = best_gain;
                    let mut span_seps = Vec::with_capacity(b - a + 1);
                    span_seps.push(String::new());
                    if b > a + 1 {
                        span_seps.extend_from_slice(&seps[a + 1..b]);
                    }
                    span_seps.push(String::new());
                    worst_span_text = reconstruct_spans(&surf_toks[a..b], &span_seps).trim().to_string();

                    let mut masked_toks = Vec::with_capacity(n - (b - a) + 1);
                    masked_toks.extend_from_slice(&surf_toks[..a]);
                    masked_toks.push("[___]".to_string());
                    masked_toks.extend_from_slice(&surf_toks[b..]);
                    let mut masked_seps = Vec::with_capacity(masked_toks.len() + 1);
                    masked_seps.extend_from_slice(&seps[..a + 1]);
                    masked_seps.extend_from_slice(&seps[b..]);
                    masked_template = reconstruct_spans(&masked_toks, &masked_seps);
                }
            }
        }

        // Safe masked template (only masks verified Tier-1 or high-confidence foreign token)
        let safe_masked_template = foreign_tokens.first().and_then(|ft| {
            if tier1_indices.contains(&ft.token_index) || ft.score >= 0.45 {
                let mut mt = surf_toks.clone();
                mt[ft.token_index] = "[___]".to_string();
                Some(reconstruct_spans(&mt, &seps))
            } else {
                None
            }
        });

        // --- Missing project terms (morphology-safe + content-word gated) ---
        let mut missing_terms: Vec<MissingTerm> = Vec::new();
        let t_set: AHashSet<&str> = w_toks_cf.iter().map(|s| s.as_str()).collect();
        let t_views_all: AHashSet<String> = w_toks_cf
            .iter()
            .flat_map(|w| word_morph_views_universal(w))
            .collect();

        for h in self.extract_glossary(source, &GlossaryOptions::default()) {
            if let Some(first) = h.targets.first() {
                let any_exact = h.targets.iter().any(|t| t_set.contains(t.term.as_str()));
                if !any_exact {
                    let first_views = word_morph_views_universal(&first.term);
                    let any_morph = first_views.iter().any(|v| t_views_all.contains(v));
                    if !any_morph {
                        missing_terms.push(MissingTerm {
                            source_term: h.source_term,
                            expected_target: first.term.clone(),
                        });
                    }
                }
            }
        }
        for (i, &nf) in uot_sc.src_nulls.iter().enumerate() {
            if nf > 0.60 && i < sw.len() && !missing_terms.iter().any(|m| m.source_term == sw[i]) {
                let sdf = self.uot.s_df.get(sw[i].as_str()).copied().unwrap_or(0);
                let sidf = (log_n - (sdf as f64 + 1.0).ln()).max(0.5);
                if sdf >= 5 && sidf >= 2.3 && (sdf as f64 / n_docs as f64) <= 0.14 {
                    let expected = self
                        .base
                        .ibm1
                        .as_ref()
                        .and_then(|ibm| ibm.t_given_s.top_targets(&sw[i]).into_iter().find(|&(t, _)| t != "<NULL>").map(|(t, _)| t.to_string()))
                        .unwrap_or_default();
                    missing_terms.push(MissingTerm {
                        source_term: sw[i].clone(),
                        expected_target: expected,
                    });
                }
            }
        }
        missing_terms.truncate(4);

        SpanAnomalyReport {
            engine_version: self.engine_version.clone(),
            base_score: bd0.total,
            worst_span_idx,
            worst_span_text,
            worst_span_gain,
            masked_template,
            safe_masked_template,
            missing_terms,
            foreign_tokens,
            seam_spikes,
        }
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

            // Dual-side macro trends: Heaps' law slope, lag-1..3 autocorrelation curve, 5v rolling info/entropy drift
            let macro_m = self.macro_cal.score_passage(
                sources,
                targets,
                &self.profile,
                &self.base.src_clm,
                &self.base.tgt_clm,
            );

            rep.mean_verse_iso = v_scores.iter().sum::<f64>() / n as f64;
            rep.verse_iso_scores = v_scores;
            rep.shunted_verse_scores = Some(shunted);
            rep.context_bleed_scores = Some(bleed_scores);
            rep.local_matrix_divergence = Some(mat_div);
            rep.burstiness_divergence = Some(burst_div);
            rep.boundary_shift_indices = Some(boundary_shifts);
            rep.heaps_beta_delta = Some(macro_m.heaps_beta_delta);
            rep.heaps_beta_source = Some(macro_m.heaps_beta_source);
            rep.heaps_beta_target = Some(macro_m.heaps_beta_target);
            rep.lag_autocorr_delta = Some(macro_m.lag_autocorr_delta);
            rep.lag_autocorr_source = Some(macro_m.lag_autocorr_source);
            rep.lag_autocorr_target = Some(macro_m.lag_autocorr_target);
            rep.rolling_info_drift = Some(macro_m.rolling_info_drift);
            rep.rolling_entropy_drift = Some(macro_m.rolling_entropy_drift);
            rep.macro_drift_score = Some(macro_m.macro_drift_score);
        }
        rep
    }
}

use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};

use crate::ibm1::FastSubwordIBM1;
use crate::lm::{FastBidiWordLM, FastChar4LM};
use crate::text::{repetition_stats, split_halves, tokenize};
use crate::tfidf::{Analyzer, TfidfMatrix};

pub const ENGINE_VERSION_V12: &str = "1.2.0";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParallelPair {
    pub source: String,
    pub target: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitOptions {
    /// Engine version selector: `"latest"` (default) or `"1.2"` / `"1.2.0"`.
    pub version: String,
    /// Enable out-of-fold per-project calibration and source-difficulty residualizer (default `true`).
    pub fit_cal: bool,
    /// Maximum held-out rows used for OOF calibration (default `120`).
    pub max_cal: usize,
    /// Cap for TF-IDF echo & LM index rows (default `Some(1000)` — sub-ms sweet spot).
    pub index_cap: Option<usize>,
    /// Maximum pairs used for full-corpus subword IBM1 alignment (default `12000`).
    pub max_lexical_pairs: usize,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            version: "latest".to_string(),
            fit_cal: true,
            max_cal: 120,
            index_cap: Some(1000),
            max_lexical_pairs: 12000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    pub engine_version: String,
    pub total: f64,
    pub residual: f64,
    pub iso_profile: f64,
    pub bidi_echo: f64,
    pub lexical_cons: f64,
    pub entity_guard: f64,
    pub half_order: f64,
    pub info_mass: f64,
    pub fluency_floor: f64,
    pub clone_penalty: f64,
    pub rep_penalty: f64,
    pub source_max_idf: f64,
    pub diagnostics: Vec<String>,
    /// Localized conformal p-value in `(0, 1]` (populated by `FastIso v2.0+`). Lower = more anomalous.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conformal_p: Option<f64>,
    /// Per-lens guide-star standardized z-scores (v2.0+: `[geo, sub_ibm, uot_mass, uot_order, parity, dual_alien, surface, info_flu, triang]`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lens_z: Option<Vec<f64>>,
}

#[derive(Debug, Clone)]
struct RawFeatures {
    iso_corr: f64,
    iso_l1: f64,
    fwd_echo: f64,
    rev_echo: f64,
    align_sym: f64,
    align_excl: f64,
    entity_guard: f64,
    half_order: f64,
    log_info_ratio: f64,
    tgt_bpc: f64,
    tgt_w4: f64,
    wlm_mean: f64,
    wlm_max: f64,
    wlm_oov: f64,
    top1_tgt_sim: f64,
    top1_src_at_t: f64,
    clone_gap: f64,
    uni_rep_diff: f64,
    bi_rep_diff: f64,
    loop_hits: f64,
    src_log_words: f64,
    src_log_bits: f64,
    src_top1_sim: f64,
    src_top5_sim: f64,
    src_mean_idf: f64,
    src_max_idf: f64,
    /// Indirect triangulation bearing (v2.0+ only; unused by v1.2):
    /// subword-safe back-projection + forward-projection + symmetric reciprocal-rank echolocation.
    triang_score: f64,
    is_empty: bool,
}

impl RawFeatures {
    fn get_by_name(&self, name: &str) -> f64 {
        match name {
            "iso_corr" => self.iso_corr,
            "iso_l1" => self.iso_l1,
            "fwd_echo" => self.fwd_echo,
            "rev_echo" => self.rev_echo,
            "align_sym" => self.align_sym,
            "align_excl" => self.align_excl,
            "entity_guard" => self.entity_guard,
            "half_order" => self.half_order,
            "log_info_ratio" => self.log_info_ratio,
            "tgt_bpc" => self.tgt_bpc,
            "tgt_w4" => self.tgt_w4,
            "wlm_mean" => self.wlm_mean,
            "wlm_max" => self.wlm_max,
            "wlm_oov" => self.wlm_oov,
            "top1_tgt_sim" => self.top1_tgt_sim,
            "top1_src_at_t" => self.top1_src_at_t,
            "clone_gap" => self.clone_gap,
            "uni_rep_diff" => self.uni_rep_diff,
            "bi_rep_diff" => self.bi_rep_diff,
            "loop_hits" => self.loop_hits,
            "src_log_words" => self.src_log_words,
            "src_log_bits" => self.src_log_bits,
            "src_top1_sim" => self.src_top1_sim,
            "src_top5_sim" => self.src_top5_sim,
            "src_mean_idf" => self.src_mean_idf,
            "src_max_idf" => self.src_max_idf,
            _ => 0.0,
        }
    }

    fn source_diff_vec(&self) -> [f64; 5] {
        [
            self.src_log_words,
            self.src_log_bits,
            self.src_top1_sim,
            self.src_top5_sim,
            self.src_mean_idf,
        ]
    }
}

const CAL_KEYS: &[&str] = &[
    "iso_corr",
    "iso_l1",
    "fwd_echo",
    "rev_echo",
    "align_sym",
    "align_excl",
    "entity_guard",
    "half_order",
    "log_info_ratio",
    "tgt_bpc",
    "tgt_w4",
    "wlm_mean",
    "wlm_max",
    "wlm_oov",
    "top1_tgt_sim",
    "top1_src_at_t",
    "clone_gap",
    "uni_rep_diff",
    "bi_rep_diff",
    "loop_hits",
    "src_log_words",
    "src_log_bits",
    "src_top1_sim",
    "src_top5_sim",
    "src_mean_idf",
    "src_max_idf",
];

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

fn std_pop(xs: &[f64], mu: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let var = xs.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / xs.len() as f64;
    var.sqrt()
}

fn percentile_linear(xs: &[f64], p: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let idx = (p / 100.0) * (v.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    v[lo] + frac * (v[hi] - v[lo])
}

fn safe_pearson(p_ref: &[f64], p_cand: &[f64]) -> f64 {
    let n = p_ref.len();
    if n == 0 || p_cand.len() != n {
        return 0.0;
    }
    let mr = mean(p_ref);
    let mc = mean(p_cand);
    let mut num = 0.0f64;
    let mut dr2 = 0.0f64;
    let mut dc2 = 0.0f64;
    for i in 0..n {
        let dr = p_ref[i] - mr;
        let dc = p_cand[i] - mc;
        num += dr * dc;
        dr2 += dr * dr;
        dc2 += dc * dc;
    }
    let nr = dr2.sqrt();
    let nc = dc2.sqrt();
    if nr < 1e-12 || nc < 1e-12 {
        0.0
    } else {
        num / (nr * nc)
    }
}

fn safe_z_l1(p_ref: &[f64], p_cand: &[f64]) -> f64 {
    let n = p_ref.len();
    if n == 0 || p_cand.len() != n {
        return 0.0;
    }
    let mr = mean(p_ref);
    let sr = std_pop(p_ref, mr);
    let sr = if sr > 1e-9 { sr } else { 1.0 };

    let mc = mean(p_cand);
    let sc = std_pop(p_cand, mc);
    let sc = if sc > 1e-9 { sc } else { 1.0 };

    let mut acc = 0.0f64;
    for i in 0..n {
        let zr = (p_ref[i] - mr) / sr;
        let zc = (p_cand[i] - mc) / sc;
        acc += (zc - zr).abs();
    }
    -(acc / n as f64)
}

fn top_k_indices(scores: &[f64], k: usize) -> Vec<usize> {
    let mut idxs: Vec<usize> = (0..scores.len()).collect();
    idxs.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    idxs.truncate(k);
    idxs
}

/// Solve small N x N linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_linear<const N: usize>(mut a: [[f64; N]; N], mut b: [f64; N]) -> Option<[f64; N]> {
    for col in 0..N {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for r in (col + 1)..N {
            let v = a[r][col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-15 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let piv = a[col][col];
        for r in (col + 1)..N {
            let factor = a[r][col] / piv;
            a[r][col] = 0.0;
            for c in (col + 1)..N {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = [0.0f64; N];
    for r in (0..N).rev() {
        let mut sum = b[r];
        for c in (r + 1)..N {
            sum -= a[r][c] * x[c];
        }
        x[r] = sum / a[r][r];
    }
    Some(x)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastIsoV12 {
    pub engine_version: String,
    pub n_corpus: usize,
    pub n_lexical: usize,
    pub vec_s: TfidfMatrix,
    pub vec_t: TfidfMatrix,
    pub wvec_s: TfidfMatrix,
    pub wvec_t: TfidfMatrix,
    pub contrast_idx: Vec<usize>,
    pub src_clm: FastChar4LM,
    pub tgt_clm: FastChar4LM,
    pub tgt_wlm: FastBidiWordLM,
    pub ibm1: Option<FastSubwordIBM1>,
    pub cal_mu: AHashMap<String, f64>,
    pub cal_sd: AHashMap<String, f64>,
    pub cal_q98: AHashMap<String, f64>,
    pub diff_weights: Option<[f64; 6]>,
    pub diff_feat_mu: Option<[f64; 5]>,
    pub diff_feat_sd: Option<[f64; 5]>,
}

impl FastIsoV12 {
    pub fn fit(pairs: &[ParallelPair], opts: &FitOptions) -> Self {
        let all_rows: Vec<&ParallelPair> = pairs
            .iter()
            .filter(|r| !r.source.trim().is_empty() && !r.target.trim().is_empty())
            .collect();
        Self::fit_internal(&all_rows, &all_rows, opts.fit_cal, opts.max_cal, opts.index_cap, opts.max_lexical_pairs).0
    }

    /// Fit `FastIsoV12` and also return the exact out-of-fold calibration tuples
    /// `(pair, breakdown, src_diff_vec_5d, triang_score)` computed during calibration so `FastIsoV20`
    /// never has to refit `FastSubwordIBM1` a second time.
    pub(crate) fn fit_with_oof(
        pairs: &[ParallelPair],
        opts: &FitOptions,
    ) -> (Self, Vec<(ParallelPair, ScoreBreakdown, [f64; 5], f64)>) {
        let all_rows: Vec<&ParallelPair> = pairs
            .iter()
            .filter(|r| !r.source.trim().is_empty() && !r.target.trim().is_empty())
            .collect();
        Self::fit_internal(&all_rows, &all_rows, opts.fit_cal, opts.max_cal, opts.index_cap, opts.max_lexical_pairs)
    }

    fn fit_internal(
        all_rows: &[&ParallelPair],
        lex_all: &[&ParallelPair],
        fit_cal: bool,
        max_cal: usize,
        index_cap: Option<usize>,
        max_lexical_pairs: usize,
    ) -> (Self, Vec<(ParallelPair, ScoreBreakdown, [f64; 5], f64)>) {
        let idx_rows: Vec<&ParallelPair> = match index_cap {
            Some(cap) if all_rows.len() > cap && cap > 0 => {
                let step = all_rows.len() as f64 / cap as f64;
                (0..cap).map(|i| all_rows[(i as f64 * step) as usize]).collect()
            }
            _ => all_rows.to_vec(),
        };

        let n_corpus = idx_rows.len();
        let n_lexical = lex_all.len();
        let src_texts: Vec<String> = idx_rows.iter().map(|r| r.source.clone()).collect();
        let tgt_texts: Vec<String> = idx_rows.iter().map(|r| r.target.clone()).collect();
        let src_toks: Vec<Vec<String>> = src_texts.iter().map(|s| tokenize(s)).collect();
        let tgt_toks: Vec<Vec<String>> = tgt_texts.iter().map(|t| tokenize(t)).collect();

        let min_df = if n_corpus < 80 { 1 } else { 2 };
        let vec_s = TfidfMatrix::fit(&src_texts, Analyzer::CharWb35, min_df, 25000);
        let vec_t = TfidfMatrix::fit(&tgt_texts, Analyzer::CharWb35, min_df, 25000);
        let wvec_s = TfidfMatrix::fit(&src_texts, Analyzer::Word, min_df, 18000);
        let wvec_t = TfidfMatrix::fit(&tgt_texts, Analyzer::Word, min_df, 18000);

        let k_contrast = 24usize.min(n_corpus);
        let contrast_idx: Vec<usize> = if k_contrast == 0 {
            Vec::new()
        } else if k_contrast == 1 {
            vec![0]
        } else {
            let max_i = (n_corpus - 1) as f64;
            let denom = (k_contrast - 1) as f64;
            (0..k_contrast)
                .map(|i| ((i as f64) * max_i / denom) as usize)
                .collect()
        };

        let src_clm = FastChar4LM::fit(&src_texts, 8000);
        let tgt_clm = FastChar4LM::fit(&tgt_texts, 8000);
        let tgt_wlm = FastBidiWordLM::fit(&tgt_toks);

        let ibm1 = if lex_all.len() >= 25 {
            let lex_s: Vec<Vec<String>> = lex_all.iter().map(|r| tokenize(&r.source)).collect();
            let lex_t: Vec<Vec<String>> = lex_all.iter().map(|r| tokenize(&r.target)).collect();
            Some(FastSubwordIBM1::fit(&lex_s, &lex_t, 3, max_lexical_pairs))
        } else {
            None
        };

        let mut scorer = Self {
            engine_version: ENGINE_VERSION_V12.to_string(),
            n_corpus,
            n_lexical,
            vec_s,
            vec_t,
            wvec_s,
            wvec_t,
            contrast_idx,
            src_clm,
            tgt_clm,
            tgt_wlm,
            ibm1,
            cal_mu: AHashMap::new(),
            cal_sd: AHashMap::new(),
            cal_q98: AHashMap::new(),
            diff_weights: None,
            diff_feat_mu: None,
            diff_feat_sd: None,
        };

        let mut oof_records: Vec<(ParallelPair, ScoreBreakdown, [f64; 5], f64)> = Vec::new();

        if fit_cal && n_corpus >= 80 {
            let cal_n = max_cal.min((n_corpus / 8).max(24));
            let step = n_corpus as f64 / cal_n as f64;
            let mut cal_set = AHashSet::with_capacity(cal_n);
            for i in 0..cal_n {
                cal_set.insert((i as f64 * step) as usize);
            }
            let mut cal_indices: Vec<usize> = cal_set.iter().copied().collect();
            cal_indices.sort_unstable();

            let cal_rows: Vec<&ParallelPair> = cal_indices.iter().map(|&i| idx_rows[i]).collect();
            let cal_src_set: AHashSet<&str> = cal_rows.iter().map(|r| r.source.as_str()).collect();
            let train_idx: Vec<&ParallelPair> = (0..n_corpus)
                .filter(|i| !cal_set.contains(i))
                .map(|i| idx_rows[i])
                .collect();
            let train_lex: Vec<&ParallelPair> = lex_all
                .iter()
                .copied()
                .filter(|r| !cal_src_set.contains(r.source.as_str()))
                .collect();

            let (sub, _) = Self::fit_internal(&train_idx, &train_lex, false, max_cal, None, max_lexical_pairs);
            let raw_list: Vec<RawFeatures> = cal_rows
                .iter()
                .map(|r| sub.raw_batch(&r.source, &[r.target.as_str()]).into_iter().next().unwrap())
                .collect();

            for &key in CAL_KEYS {
                let vals: Vec<f64> = raw_list.iter().map(|r| r.get_by_name(key)).collect();
                let mu = mean(&vals);
                let sd = std_pop(&vals, mu);
                let q98 = percentile_linear(&vals, 98.0);
                scorer.cal_mu.insert(key.to_string(), mu);
                scorer.cal_sd.insert(key.to_string(), if sd > 1e-6 { sd } else { 1.0 });
                scorer.cal_q98.insert(key.to_string(), q98);
            }

            // Fit 5-feature Ridge baseline E[total | source_difficulty]
            let cal_bds: Vec<ScoreBreakdown> = raw_list.iter().map(|r| scorer.combine_raw(r)).collect();
            let cal_totals: Vec<f64> = cal_bds.iter().map(|b| b.total).collect();
            let x_diff: Vec<[f64; 5]> = raw_list.iter().map(|r| r.source_diff_vec()).collect();
            let mut f_mu = [0.0f64; 5];
            let mut f_sd = [1.0f64; 5];
            for j in 0..5 {
                let col: Vec<f64> = x_diff.iter().map(|row| row[j]).collect();
                f_mu[j] = mean(&col);
                let s = std_pop(&col, f_mu[j]);
                f_sd[j] = if s > 1e-6 { s } else { 1.0 };
            }

            // Xb^T Xb + reg (6x6) and Xb^T y (6)
            let mut xtx = [[0.0f64; 6]; 6];
            let mut xty = [0.0f64; 6];
            for (row, &y) in x_diff.iter().zip(cal_totals.iter()) {
                let mut xb = [1.0f64; 6];
                for j in 0..5 {
                    xb[j + 1] = (row[j] - f_mu[j]) / f_sd[j];
                }
                for r in 0..6 {
                    xty[r] += xb[r] * y;
                    for c in 0..6 {
                        xtx[r][c] += xb[r] * xb[c];
                    }
                }
            }
            for j in 1..6 {
                xtx[j][j] += 10.0;
            }
            if let Some(w) = solve_linear(xtx, xty) {
                scorer.diff_weights = Some(w);
                scorer.diff_feat_mu = Some(f_mu);
                scorer.diff_feat_sd = Some(f_sd);
            }

            for (((pair, bd), dv), raw) in cal_rows
                .into_iter()
                .zip(cal_bds.into_iter())
                .zip(x_diff.into_iter())
                .zip(raw_list.iter())
            {
                oof_records.push((pair.clone(), bd, dv, raw.triang_score));
            }
        } else if fit_cal && n_corpus >= 6 {
            let mut ratios = Vec::with_capacity(n_corpus);
            let mut bpcs = Vec::with_capacity(n_corpus);
            let mut wsurps = Vec::with_capacity(n_corpus);
            let mut u_reps = Vec::with_capacity(n_corpus);
            let mut b_reps = Vec::with_capacity(n_corpus);

            for i in 0..n_corpus {
                let (sb, _, _) = scorer.src_clm.score_text(&src_texts[i]);
                let (tb, tbpc, _) = scorer.tgt_clm.score_text(&tgt_texts[i]);
                ratios.push(((tb + 4.0) / (sb + 4.0)).ln());
                bpcs.push(tbpc);
                let (ws, _, _) = scorer.tgt_wlm.score_tokens(&tgt_toks[i]);
                wsurps.push(ws);
                let (ur, br, _) = repetition_stats(&src_toks[i], &tgt_toks[i]);
                u_reps.push(ur);
                b_reps.push(br);
            }
            let r_mu = mean(&ratios);
            let b_mu = mean(&bpcs);
            let w_mu = mean(&wsurps);
            scorer.cal_mu.insert("log_info_ratio".to_string(), r_mu);
            scorer.cal_sd.insert("log_info_ratio".to_string(), std_pop(&ratios, r_mu).max(0.15));
            scorer.cal_mu.insert("tgt_bpc".to_string(), b_mu);
            scorer.cal_sd.insert("tgt_bpc".to_string(), std_pop(&bpcs, b_mu).max(0.4));
            scorer.cal_mu.insert("wlm_mean".to_string(), w_mu);
            scorer.cal_sd.insert("wlm_mean".to_string(), std_pop(&wsurps, w_mu).max(1.0));
            scorer.cal_q98.insert("uni_rep_diff".to_string(), percentile_linear(&u_reps, 98.0));
            scorer.cal_q98.insert("bi_rep_diff".to_string(), percentile_linear(&b_reps, 98.0));
        }

        (scorer, oof_records)
    }

    pub fn rebuild_transient_indexes(&mut self) {
        self.vec_s.rebuild_csc();
        self.vec_t.rebuild_csc();
        self.wvec_s.rebuild_csc();
        self.wvec_t.rebuild_csc();
    }

    fn predict_expected_total(&self, r: &RawFeatures) -> f64 {
        let (Some(w), Some(mu), Some(sd)) = (self.diff_weights, self.diff_feat_mu, self.diff_feat_sd) else {
            return 0.0;
        };
        let x = r.source_diff_vec();
        let mut pred = w[0];
        for j in 0..5 {
            pred += w[j + 1] * ((x[j] - mu[j]) / sd[j]);
        }
        pred
    }

    fn z(&self, key: &str, val: f64, default_mu: f64, default_sd: f64) -> f64 {
        let mu = self.cal_mu.get(key).copied().unwrap_or(default_mu);
        let sd = self.cal_sd.get(key).copied().unwrap_or(default_sd);
        let denom = if sd > 1e-6 { sd } else { 1.0 };
        ((val - mu) / denom).clamp(-6.0, 6.0)
    }

    fn raw_batch(&self, source: &str, candidates: &[&str]) -> Vec<RawFeatures> {
        let n = self.n_corpus;
        let st = tokenize(source);
        let (s_bits, _, _) = self.src_clm.score_text(source);

        let (src_mean_idf, src_max_idf) = if let (Some(ref ibm), false) = (&self.ibm1, st.is_empty()) {
            let mut sum = 0.0f64;
            let mut mx = 0.0f64;
            for w in &st {
                let idf = ibm.src_idf.get(w.as_str()).copied().unwrap_or(6.0) as f64;
                sum += idf;
                if idf > mx {
                    mx = idf;
                }
            }
            (sum / st.len() as f64, mx)
        } else {
            (4.0, 5.0)
        };

        let vs_c = self.vec_s.transform_one(source);
        let sim_s = self.vec_s.dot_all(&vs_c);
        let vs_w = self.wvec_s.transform_one(source);
        let wsim_s = self.wvec_s.dot_all(&vs_w);

        let k_top = 24usize.min(n);
        let (top_s, anc_idx, p_s_c, p_s_w, max_sim_s, top5_sim_s) = if k_top >= 4 {
            let top_s = top_k_indices(&sim_s, k_top);
            let mut anc = Vec::with_capacity(top_s.len() + self.contrast_idx.len());
            anc.extend_from_slice(&top_s);
            anc.extend_from_slice(&self.contrast_idx);
            anc.sort_unstable();
            anc.dedup();
            let p_s_c: Vec<f64> = anc.iter().map(|&i| sim_s[i]).collect();
            let p_s_w: Vec<f64> = anc.iter().map(|&i| wsim_s[i]).collect();
            let max_sim = sim_s[top_s[0]];
            let k5 = 5usize.min(top_s.len());
            let top5_sim = top_s[..k5].iter().map(|&i| sim_s[i]).sum::<f64>() / k5 as f64;
            (top_s, anc, p_s_c, p_s_w, max_sim, top5_sim)
        } else {
            let all_i: Vec<usize> = (0..n).collect();
            let max_sim = sim_s.iter().copied().fold(0.0f64, f64::max);
            (all_i.clone(), all_i, sim_s.clone(), wsim_s.clone(), max_sim, max_sim)
        };

        // Directional half-split source anchors
        let (sh1, sh2) = split_halves(source);
        let sim_sh1 = self.vec_s.dot_all(&self.vec_s.transform_one(&sh1));
        let sim_sh2 = self.vec_s.dot_all(&self.vec_s.transform_one(&sh2));
        let k_h = 6usize.min(n);
        let top_h1 = top_k_indices(&sim_sh1, k_h);
        let top_h2 = top_k_indices(&sim_sh2, k_h);

        let k_echo = 12usize.min(top_s.len());
        let top_echo = &top_s[..k_echo];
        let k_rev = 12usize.min(n);
        let neg_s_mean = if !self.contrast_idx.is_empty() {
            self.contrast_idx.iter().map(|&i| sim_s[i]).sum::<f64>() / self.contrast_idx.len() as f64
        } else {
            0.0
        };

        let src_log_words = (st.len() as f64 + 1.0).ln();
        let src_log_bits = (s_bits + 4.0).ln();

        let mut out = Vec::with_capacity(candidates.len());
        for &cand in candidates {
            let vt_c = self.vec_t.transform_one(cand);
            let vt_w = self.wvec_t.transform_one(cand);

            // Half-split target order consistency
            let (ch1, ch2) = split_halves(cand);
            let vth1 = self.vec_t.transform_one(&ch1);
            let vth2 = self.vec_t.transform_one(&ch2);
            let s11 = mean(&self.vec_t.dot_rows(&vth1, &top_h1));
            let s22 = mean(&self.vec_t.dot_rows(&vth2, &top_h2));
            let s21 = mean(&self.vec_t.dot_rows(&vth2, &top_h1));
            let s12 = mean(&self.vec_t.dot_rows(&vth1, &top_h2));
            let half_order = (s11 + s22) - (s21 + s12);

            let p_t_c = self.vec_t.dot_rows(&vt_c, &anc_idx);
            let p_t_w = self.wvec_t.dot_rows(&vt_w, &anc_idx);

            let iso_corr_c = safe_pearson(&p_s_c, &p_t_c);
            let iso_corr_w = safe_pearson(&p_s_w, &p_t_w);
            let iso_l1_c = safe_z_l1(&p_s_c, &p_t_c);
            let iso_l1_w = safe_z_l1(&p_s_w, &p_t_w);

            let fwd_echo_c = mean(&self.vec_t.dot_rows(&vt_c, top_echo))
                - mean(&self.vec_t.dot_rows(&vt_c, &self.contrast_idx));
            let fwd_echo_w = mean(&self.wvec_t.dot_rows(&vt_w, top_echo))
                - mean(&self.wvec_t.dot_rows(&vt_w, &self.contrast_idx));

            let sim_t_full = self.vec_t.dot_all(&vt_c);
            let (rev_echo_c, top1_tgt_sim, top1_src_at_t, clone_gap, triang_score) = if n > 0 {
                let top_t = top_k_indices(&sim_t_full, k_rev);
                let rev = top_t.iter().map(|&i| sim_s[i]).sum::<f64>() / top_t.len() as f64 - neg_s_mean;
                let t1_idx = top_t[0];
                let t1_sim = sim_t_full[t1_idx];
                let s_at_t1 = sim_s[t1_idx];
                let cg = t1_sim - max_sim_s.max(s_at_t1);

                // Strictly indirect triangulation bearings (reusing already-computed sim_s, sim_t_full, top_s, top_t):
                // 1) Reverse Bearing (T_top5 -> S_top5 -> covers actual source x in char 3-5gram space)
                let k_bp = 5usize.min(top_t.len());
                let back_proj = self.vec_s.union_coverage(&vs_c, &top_t[..k_bp]);
                // 2) Forward Bearing (S_top5 -> T_top5 -> covers candidate y in char 3-5gram space)
                let k_fp = 5usize.min(top_s.len());
                let fwd_proj = self.vec_t.union_coverage(&vt_c, &top_s[..k_fp]);
                // 3) Symmetric Reciprocal-Rank Echolocation (hubness-free MRR in O(8 * n), zero sort!)
                let k_rr = 8usize.min(top_s.len()).min(top_t.len());
                let mut mrr_st = 0.0f64;
                let mut mrr_ts = 0.0f64;
                for r in 0..k_rr {
                    let s_id = top_s[r];
                    let tv = sim_t_full[s_id];
                    let rank_t = 1usize + sim_t_full.iter().filter(|&&v| v > tv).count();
                    mrr_st += 1.0 / (2.0 + rank_t as f64);

                    let t_id = top_t[r];
                    let sv = sim_s[t_id];
                    let rank_s = 1usize + sim_s.iter().filter(|&&v| v > sv).count();
                    mrr_ts += 1.0 / (2.0 + rank_s as f64);
                }
                let rr_echo = if k_rr > 0 { 0.5 * (mrr_st + mrr_ts) / k_rr as f64 } else { 0.0 };
                let tri = 0.55 * back_proj + 0.25 * fwd_proj + 0.90 * rr_echo;

                (rev, t1_sim, s_at_t1, cg, tri)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0)
            };

            let tt = tokenize(cand);
            let (t_bits, t_bpc, t_w4) = self.tgt_clm.score_text(cand);
            let (w_mean, w_max, w_oov) = self.tgt_wlm.score_tokens(&tt);
            let log_info_ratio = ((t_bits + 4.0) / (s_bits + 4.0)).ln();
            let (uni_rep_diff, bi_rep_diff, loop_hits) = repetition_stats(&st, &tt);

            let (al_f, al_r, al_miss, al_forgn, ent_m, ent_f) = if let Some(ref ibm) = self.ibm1 {
                ibm.score_pair(&st, &tt)
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

            out.push(RawFeatures {
                iso_corr: 0.6 * iso_corr_c + 0.4 * iso_corr_w,
                iso_l1: 0.6 * iso_l1_c + 0.4 * iso_l1_w,
                fwd_echo: 0.6 * fwd_echo_c + 0.4 * fwd_echo_w,
                rev_echo: rev_echo_c,
                align_sym: 0.5 * (al_f + al_r),
                align_excl: 0.5 * (al_miss + al_forgn),
                entity_guard: 0.5 * (ent_m + ent_f),
                half_order,
                log_info_ratio,
                tgt_bpc: t_bpc,
                tgt_w4: t_w4,
                wlm_mean: w_mean,
                wlm_max: w_max,
                wlm_oov: w_oov,
                top1_tgt_sim,
                top1_src_at_t,
                clone_gap,
                uni_rep_diff,
                bi_rep_diff,
                loop_hits,
                src_log_words,
                src_log_bits,
                src_top1_sim: max_sim_s,
                src_top5_sim: top5_sim_s,
                src_mean_idf,
                src_max_idf,
                triang_score,
                is_empty: cand.trim().is_empty(),
            });
        }
        out
    }

    fn combine_raw(&self, r: &RawFeatures) -> ScoreBreakdown {
        let has_cal = self.cal_mu.contains_key("iso_corr");
        let has_ibm = self.ibm1.is_some();

        let (z_corr, z_l1, z_fwd, z_rev, z_als, z_ale, z_ent, z_ho, z_ir, z_bpc, z_w4, z_wlm, z_wmax) = if has_cal {
            (
                self.z("iso_corr", r.iso_corr, 0.0, 1.0),
                self.z("iso_l1", r.iso_l1, 0.0, 1.0),
                self.z("fwd_echo", r.fwd_echo, 0.0, 1.0),
                self.z("rev_echo", r.rev_echo, 0.0, 1.0),
                if has_ibm { self.z("align_sym", r.align_sym, 0.0, 1.0) } else { 0.0 },
                if has_ibm { self.z("align_excl", r.align_excl, 0.0, 1.0) } else { 0.0 },
                if has_ibm { self.z("entity_guard", r.entity_guard, 0.0, 1.0) } else { 0.0 },
                self.z("half_order", r.half_order, 0.0, 1.0),
                self.z("log_info_ratio", r.log_info_ratio, 0.0, 1.0),
                self.z("tgt_bpc", r.tgt_bpc, 0.0, 1.0),
                self.z("tgt_w4", r.tgt_w4, 0.0, 1.0),
                self.z("wlm_mean", r.wlm_mean, 0.0, 1.0),
                self.z("wlm_max", r.wlm_max, 0.0, 1.0),
            )
        } else {
            (
                (r.iso_corr - 0.35) / 0.25,
                (r.iso_l1 + 0.9) / 0.35,
                r.fwd_echo / 0.15,
                r.rev_echo / 0.15,
                0.0,
                0.0,
                0.0,
                0.0,
                self.z("log_info_ratio", r.log_info_ratio, 0.0, 0.35),
                self.z("tgt_bpc", r.tgt_bpc, 3.0, 0.8),
                0.0,
                self.z("wlm_mean", r.wlm_mean, 7.0, 2.0),
                0.0,
            )
        };

        let iso_profile = 0.65 * z_corr + 0.35 * z_l1;
        let bidi_echo = 0.50 * z_fwd + 0.50 * z_rev;
        let lexical_cons = if has_ibm { 0.55 * z_als + 0.45 * z_ale } else { 0.0 };
        let entity_guard = if has_ibm { z_ent.min(0.5) } else { 0.0 };
        let half_order_term = z_ho.clamp(-2.5, 1.5);
        let info_mass = -(z_ir.abs() - 0.4).max(0.0) * 1.1;

        let rarity_slack = if r.src_max_idf >= 5.5 { 0.25 } else { 0.0 };
        let bad_char = (z_bpc - 0.4).max(0.0) + 0.5 * (z_w4 - 1.0).max(0.0);
        let bad_word =
            (z_wlm - (0.4 + rarity_slack)).max(0.0) + 0.4 * (z_wmax - (1.2 + rarity_slack)).max(0.0);
        let fluency_floor = -(0.55 * bad_char + 0.85 * bad_word);

        let q98_cg = (self.cal_q98.get("clone_gap").copied().unwrap_or(0.22) + 0.04).max(0.22);
        let t1_sim = r.top1_tgt_sim;
        let s_at_t1 = r.top1_src_at_t;
        let mut clone_ex = 0.0f64;
        if t1_sim > 0.65 {
            clone_ex = (r.clone_gap - q98_cg).max(0.0);
            if t1_sim > 0.80 && s_at_t1 < 0.72 {
                clone_ex = clone_ex.max((t1_sim - s_at_t1) * 1.8);
            }
        }
        let clone_pen = -6.0 * clone_ex;

        let q98_ur = (self.cal_q98.get("uni_rep_diff").copied().unwrap_or(0.18) + 0.05).max(0.18);
        let q98_br = (self.cal_q98.get("bi_rep_diff").copied().unwrap_or(0.12) + 0.05).max(0.12);
        let q98_lp = (self.cal_q98.get("loop_hits").copied().unwrap_or(0.08) + 0.04).max(0.08);
        let rep_ex = (r.uni_rep_diff - q98_ur).max(0.0) * 2.5
            + (r.bi_rep_diff - q98_br).max(0.0) * 4.0
            + (r.loop_hits - q98_lp).max(0.0) * 6.0;
        let rep_pen = -3.0 * rep_ex;

        let total = 1.05 * iso_profile
            + 1.20 * bidi_echo
            + if has_ibm { 0.95 * lexical_cons } else { 0.0 }
            + if has_ibm { 0.65 * entity_guard } else { 0.0 }
            + 0.25 * half_order_term
            + 0.70 * info_mass
            + 0.85 * fluency_floor
            + clone_pen
            + rep_pen;

        let mut diagnostics = Vec::new();
        if clone_ex > 0.06 {
            diagnostics.push("over-copies an existing reference verse".to_string());
        }
        if rep_ex > 0.15 {
            diagnostics.push("contains repetitive phrasing loop".to_string());
        }
        if z_ir < -1.5 {
            diagnostics.push("too short / likely missing source content".to_string());
        } else if z_ir > 1.5 {
            diagnostics.push("too verbose / likely extra unsupported content".to_string());
        }
        if has_ibm && z_ent < -1.3 {
            diagnostics.push("key named entity or high-IDF concept missing or swapped".to_string());
        }
        if bad_word > 1.2 || bad_char > 1.2 {
            diagnostics.push("unnatural word order or spelling for this project".to_string());
        }

        let exp_t = self.predict_expected_total(r);
        ScoreBreakdown {
            engine_version: self.engine_version.clone(),
            total,
            residual: total - exp_t,
            iso_profile,
            bidi_echo,
            lexical_cons,
            entity_guard,
            half_order: half_order_term,
            info_mass,
            fluency_floor,
            clone_penalty: clone_pen,
            rep_penalty: rep_pen,
            source_max_idf: r.src_max_idf,
            diagnostics,
            conformal_p: None,
            lens_z: None,
        }
    }

    pub(crate) fn select_s_anchors(
        &self,
        source: &str,
        k_top: usize,
        k_contrast: usize,
        exclude: Option<&AHashSet<usize>>,
    ) -> Vec<usize> {
        let n = self.n_corpus;
        if n == 0 {
            return Vec::new();
        }
        let vs_c = self.vec_s.transform_one(source);
        let sim_s = self.vec_s.dot_all(&vs_c);
        let mut ranked: Vec<usize> = (0..n)
            .filter(|i| exclude.map(|s| !s.contains(i)).unwrap_or(true))
            .collect();
        ranked.sort_by(|&a, &b| {
            sim_s[b]
                .partial_cmp(&sim_s[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        ranked.truncate(k_top);

        let mut anc = ranked;
        if k_contrast > 0 && !self.contrast_idx.is_empty() {
            let take_c = k_contrast.min(self.contrast_idx.len());
            let step = self.contrast_idx.len() as f64 / take_c as f64;
            for j in 0..take_c {
                let id = self.contrast_idx[(j as f64 * step) as usize];
                if exclude.map(|s| !s.contains(&id)).unwrap_or(true) {
                    anc.push(id);
                }
            }
        }
        anc.sort_unstable();
        anc.dedup();
        anc
    }

    pub fn score_batch(&self, source: &str, candidates: &[&str]) -> Vec<ScoreBreakdown> {
        self.score_batch_with_diff(source, candidates).into_iter().map(|(bd, _, _)| bd).collect()
    }

    pub(crate) fn score_batch_with_diff(&self, source: &str, candidates: &[&str]) -> Vec<(ScoreBreakdown, [f64; 5], f64)> {
        let raws = self.raw_batch(source, candidates);
        raws.iter()
            .map(|r| {
                let dv = r.source_diff_vec();
                let bd = if r.is_empty {
                    ScoreBreakdown {
                        engine_version: self.engine_version.clone(),
                        total: -15.0,
                        residual: -15.0,
                        iso_profile: -5.0,
                        bidi_echo: -5.0,
                        lexical_cons: -5.0,
                        entity_guard: -5.0,
                        half_order: -2.0,
                        info_mass: -5.0,
                        fluency_floor: -5.0,
                        clone_penalty: 0.0,
                        rep_penalty: 0.0,
                        source_max_idf: r.src_max_idf,
                        diagnostics: vec!["empty output".to_string()],
                        conformal_p: None,
                        lens_z: None,
                    }
                } else {
                    self.combine_raw(r)
                };
                (bd, dv, r.triang_score)
            })
            .collect()
    }
}

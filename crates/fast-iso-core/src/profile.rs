use ahash::AHashMap;
use serde::{Deserialize, Serialize};

use unicode_normalization::UnicodeNormalization;

use crate::lm::FastChar4LM;
use crate::text::tokenize;

/// Simple 1D linear calibration `y_hat = intercept + slope * x`, plus residual SD.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct LinearCal1D {
    pub intercept: f32,
    pub slope: f32,
    pub sd: f32,
}

impl LinearCal1D {
    pub(crate) fn fit(xs: &[f64], ys: &[f64], sd_floor: f64) -> Self {
        let n = xs.len().min(ys.len());
        if n < 8 {
            return Self {
                intercept: 0.0,
                slope: 0.0,
                sd: sd_floor.max(0.1) as f32,
            };
        }
        let nf = n as f64;
        let mx = xs[..n].iter().sum::<f64>() / nf;
        let my = ys[..n].iter().sum::<f64>() / nf;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for i in 0..n {
            let dx = xs[i] - mx;
            num += dx * (ys[i] - my);
            den += dx * dx;
        }
        let slope = if den > 1e-6 { num / den } else { 0.0 };
        let intercept = my - slope * mx;
        let mut v = 0.0f64;
        for i in 0..n {
            let r = ys[i] - (intercept + slope * xs[i]);
            v += r * r;
        }
        let sd = (v / nf).sqrt().max(sd_floor);
        Self {
            intercept: intercept as f32,
            slope: slope as f32,
            sd: sd as f32,
        }
    }

    #[inline]
    pub(crate) fn expected(&self, x: f64) -> f64 {
        self.intercept as f64 + (self.slope as f64) * x
    }

    #[inline]
    pub(crate) fn z_res(&self, x: f64, y: f64) -> f64 {
        (y - self.expected(x)) / (self.sd as f64).max(1e-4)
    }
}

/// Strictly monolingual Zipfian rank table + Bayesian-shrunk skip-gram C-score model (`d=1`, `d=2..3`).
/// Never compares source directly to target — operates purely inside one language!
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MonolingualZipfSkip {
    pub vocab: AHashMap<String, u32>,
    /// Token frequency indexed by `vocab_id`.
    pub tf: Vec<u32>,
    /// Normalized Zipfian log-rank `ln(rank) / ln(V + 2)` in `[0, 1]`, indexed by `vocab_id`.
    pub zipf_norm: Vec<f32>,
    pub tot_toks: u64,
    /// Adjacent bigram counts `(u_id << 32) | v_id -> count` (pruned to count >= 2 for compactness).
    pub pair_d1: AHashMap<u64, u32>,
    pub tot_d1: u64,
    /// Skip-gram counts (`d = 2, 3`), pruned to count >= 2.
    pub pair_skip: AHashMap<u64, u32>,
    pub tot_skip: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MonoSegmentStats {
    pub zipf_p90: f64,
    pub c_d1_mean: f64,
    pub c_d1_p15: f64,
    pub c_skip_mean: f64,
    pub c_skip_p15: f64,
}

impl MonolingualZipfSkip {
    pub fn fit(tok_docs: &[Vec<String>]) -> Self {
        let mut vocab: AHashMap<String, u32> = AHashMap::new();
        let mut tf: Vec<u32> = Vec::new();
        let mut id_docs: Vec<Vec<u32>> = Vec::with_capacity(tok_docs.len());
        let mut tot_toks = 0u64;

        for doc in tok_docs {
            let mut row = Vec::with_capacity(doc.len());
            for w in doc {
                let id = if let Some(&existing) = vocab.get(w.as_str()) {
                    tf[existing as usize] += 1;
                    existing
                } else {
                    let next = tf.len() as u32;
                    vocab.insert(w.clone(), next);
                    tf.push(1);
                    next
                };
                row.push(id);
                tot_toks += 1;
            }
            id_docs.push(row);
        }

        let n_v = tf.len();
        let mut order: Vec<usize> = (0..n_v).collect();
        order.sort_unstable_by(|&a, &b| tf[b].cmp(&tf[a]).then_with(|| a.cmp(&b)));
        let log_v = (n_v as f64 + 2.0).ln();
        let mut zipf_norm = vec![0.5f32; n_v];
        for (rank, &id) in order.iter().enumerate() {
            zipf_norm[id] = ((rank as f64 + 1.0).ln() / log_v) as f32;
        }

        let mut raw_d1: AHashMap<u64, u32> = AHashMap::new();
        let mut raw_skip: AHashMap<u64, u32> = AHashMap::new();
        let mut tot_d1 = 0u64;
        let mut tot_skip = 0u64;

        for row in &id_docs {
            let m = row.len();
            for i in 0..m {
                let u = row[i] as u64;
                if i + 1 < m {
                    let k = (u << 32) | (row[i + 1] as u64);
                    *raw_d1.entry(k).or_insert(0) += 1;
                    tot_d1 += 1;
                }
                for d in 2..=3 {
                    if i + d < m {
                        let k = (u << 32) | (row[i + d] as u64);
                        *raw_skip.entry(k).or_insert(0) += 1;
                        tot_skip += 1;
                    }
                }
            }
        }

        // Prune hapax pairs (count == 1) to keep binary blobs compact while preserving all attested collocations
        let pair_d1: AHashMap<u64, u32> = raw_d1.into_iter().filter(|&(_, c)| c >= 2).collect();
        let pair_skip: AHashMap<u64, u32> = raw_skip.into_iter().filter(|&(_, c)| c >= 2).collect();

        Self {
            vocab,
            tf,
            zipf_norm,
            tot_toks: tot_toks.max(1),
            pair_d1,
            tot_d1: tot_d1.max(1),
            pair_skip,
            tot_skip: tot_skip.max(1),
        }
    }

    /// Proper Bayesian-shrunk C-score (ZERO OOV blowup):
    /// - Attested pair (`cp >= 2`): `clamp(ln((cp + 0.5)/(E + 0.5)) * cp/(cp + 1.5), -2.5, 5.0)`
    /// - Unseen pair of frequent words (`cu >= 4 && cv >= 4 && E >= 0.08`): `-min(2.0, ln(1 + 4*E))`
    /// - OOV / rare pair: `0.0` (neutral, never falsely inflated!)
    #[inline]
    fn c_score(&self, uid: Option<u32>, vid: Option<u32>, pair_map: &AHashMap<u64, u32>, tot_pairs: u64) -> f64 {
        let (Some(u), Some(v)) = (uid, vid) else {
            return 0.0;
        };
        let cu = self.tf[u as usize] as f64;
        let cv = self.tf[v as usize] as f64;
        let key = ((u as u64) << 32) | (v as u64);
        let cp = pair_map.get(&key).copied().unwrap_or(0) as f64;
        let exp = (cu * cv) / (tot_pairs as f64);
        if cp > 0.0 {
            let shrink = cp / (cp + 1.5);
            (((cp + 0.5) / (exp + 0.5)).ln() * shrink).clamp(-2.5, 5.0)
        } else if cu >= 4.0 && cv >= 4.0 && exp >= 0.08 {
            -(1.0 + 4.0 * exp).ln().min(2.0)
        } else {
            0.0
        }
    }

    pub fn profile_tokens(&self, toks: &[String]) -> MonoSegmentStats {
        if toks.is_empty() {
            return MonoSegmentStats {
                zipf_p90: 0.5,
                ..Default::default()
            };
        }
        let m = toks.len();
        let mut ids: Vec<Option<u32>> = Vec::with_capacity(m);
        let mut zs: Vec<f64> = Vec::with_capacity(m);
        for w in toks {
            if let Some(&id) = self.vocab.get(w.as_str()) {
                ids.push(Some(id));
                zs.push(self.zipf_norm[id as usize] as f64);
            } else {
                ids.push(None);
                zs.push(1.12);
            }
        }
        zs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let p90_idx = ((m as f64) * 0.90).floor() as usize;
        let zipf_p90 = zs[p90_idx.min(m - 1)];

        let mut c1: Vec<f64> = Vec::with_capacity(m);
        let mut csk: Vec<f64> = Vec::with_capacity(m * 2);
        for i in 0..m {
            if i + 1 < m {
                c1.push(self.c_score(ids[i], ids[i + 1], &self.pair_d1, self.tot_d1));
            }
            for d in 2..=3 {
                if i + d < m {
                    csk.push(self.c_score(ids[i], ids[i + d], &self.pair_skip, self.tot_skip));
                }
            }
        }

        let (c_d1_mean, c_d1_p15) = if c1.is_empty() {
            (0.0, 0.0)
        } else {
            let mean = c1.iter().sum::<f64>() / c1.len() as f64;
            c1.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let p15 = c1[((c1.len() as f64) * 0.15).floor() as usize];
            (mean, p15)
        };

        let (c_skip_mean, c_skip_p15) = if csk.is_empty() {
            (0.0, 0.0)
        } else {
            let mean = csk.iter().sum::<f64>() / csk.len() as f64;
            csk.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let p15 = csk[((csk.len() as f64) * 0.15).floor() as usize];
            (mean, p15)
        };

        MonoSegmentStats {
            zipf_p90,
            c_d1_mean,
            c_d1_p15,
            c_skip_mean,
            c_skip_p15,
        }
    }

    /// Sliding-window local-vs-global Zipfian burstiness `mean_w ln(P_local(w) / P_global(w))`.
    pub fn local_burstiness(&self, toks: &[String], local_counts: &AHashMap<&str, u32>, local_tot: usize) -> f64 {
        if toks.is_empty() || local_tot == 0 {
            return 0.0;
        }
        let glob_den = (self.tot_toks as f64) + (self.tf.len() as f64) + 1.0;
        let loc_den = (local_tot as f64) + 40.0;
        let mut sum = 0.0f64;
        for w in toks {
            let gf = self.vocab.get(w.as_str()).map(|&id| self.tf[id as usize] as f64).unwrap_or(0.0);
            let lf = local_counts.get(w.as_str()).copied().unwrap_or(0) as f64;
            let pg = (gf + 1.0) / glob_den;
            let pl = (lf + 0.5) / loc_den;
            sum += (pl / pg).ln();
        }
        sum / toks.len() as f64
    }
}

/// Strictly Indirect In-Language Profile Comparator (Zipfian Rank Topography + Skip-Gram C-Score Isomorphism).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IndirectZipfSkipProfile {
    pub active: bool,
    pub src: MonolingualZipfSkip,
    pub tgt: MonolingualZipfSkip,
    pub cal_zipf_p90: LinearCal1D,
    pub cal_c_d1: LinearCal1D,
    pub cal_c_skip: LinearCal1D,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ZipfSkipScore {
    /// Combined higher-is-better consistency score (for `LENS_ZIPF_SKIP`).
    pub combined_score: f64,
    pub zipf_topo_err: f64,
    pub skip_cscore_drop: f64,
}

impl IndirectZipfSkipProfile {
    pub fn fit(src_toks: &[Vec<String>], tgt_toks: &[Vec<String>]) -> Self {
        let n = src_toks.len().min(tgt_toks.len());
        if n < 30 {
            return Self::default();
        }
        let src = MonolingualZipfSkip::fit(&src_toks[..n]);
        let tgt = MonolingualZipfSkip::fit(&tgt_toks[..n]);

        // Calibrate indirect expectations E[tgt_stat | src_stat] on up to 300 evenly spaced checked pairs
        let cal_n = n.min(300);
        let step = n as f64 / cal_n as f64;
        let mut sx_z = Vec::with_capacity(cal_n);
        let mut ty_z = Vec::with_capacity(cal_n);
        let mut sx_c1 = Vec::with_capacity(cal_n);
        let mut ty_c1 = Vec::with_capacity(cal_n);
        let mut sx_cs = Vec::with_capacity(cal_n);
        let mut ty_cs = Vec::with_capacity(cal_n);

        for i in 0..cal_n {
            let idx = (i as f64 * step) as usize;
            let sp = src.profile_tokens(&src_toks[idx]);
            let tp = tgt.profile_tokens(&tgt_toks[idx]);
            sx_z.push(sp.zipf_p90);
            ty_z.push(tp.zipf_p90);
            sx_c1.push(sp.c_d1_mean);
            ty_c1.push(tp.c_d1_mean);
            sx_cs.push(sp.c_skip_mean);
            ty_cs.push(tp.c_skip_mean);
        }

        let cal_zipf_p90 = LinearCal1D::fit(&sx_z, &ty_z, 0.05);
        let cal_c_d1 = LinearCal1D::fit(&sx_c1, &ty_c1, 0.25);
        let cal_c_skip = LinearCal1D::fit(&sx_cs, &ty_cs, 0.25);

        Self {
            active: true,
            src,
            tgt,
            cal_zipf_p90,
            cal_c_d1,
            cal_c_skip,
        }
    }

    pub fn score_tokens(&self, sw: &[String], tw: &[String]) -> ZipfSkipScore {
        if !self.active || sw.is_empty() || tw.is_empty() {
            return ZipfSkipScore::default();
        }
        let sp = self.src.profile_tokens(sw);
        let tp = self.tgt.profile_tokens(tw);

        // 1. Zipfian Rank Topography deviation (catches BOTH rare-word hallucination spikes AND flattening!)
        let zipf_topo_err = self.cal_zipf_p90.z_res(sp.zipf_p90, tp.zipf_p90).abs().min(5.0);

        // 2. Bayesian-shrunk Skip-Gram C-score drop + worst-15% unnatural collocation floor
        let c1_drop = (-self.cal_c_d1.z_res(sp.c_d1_mean, tp.c_d1_mean)).clamp(-2.5, 5.0);
        let csk_drop = (-self.cal_c_skip.z_res(sp.c_skip_mean, tp.c_skip_mean)).clamp(-2.5, 5.0);
        let skip_cscore_drop = 0.50 * c1_drop + 0.50 * csk_drop - 0.35 * (tp.c_d1_p15 + tp.c_skip_p15);

        // Higher = more consistent
        let combined_score = -(0.52 * zipf_topo_err + 0.48 * skip_cscore_drop);
        ZipfSkipScore {
            combined_score,
            zipf_topo_err,
            skip_cscore_drop,
        }
    }

    /// Compute sliding-window (±radius) local-vs-global Zipfian burstiness divergence for a contiguous passage.
    pub fn passage_burstiness_divergence(&self, sources: &[&str], targets: &[&str], radius: usize) -> Vec<f64> {
        let n = sources.len().min(targets.len());
        if !self.active || n == 0 {
            return vec![0.0; n];
        }
        let s_toks: Vec<Vec<String>> = sources[..n].iter().map(|s| tokenize(s)).collect();
        let t_toks: Vec<Vec<String>> = targets[..n].iter().map(|t| tokenize(t)).collect();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius + 1).min(n);
            let mut loc_s: AHashMap<&str, u32> = AHashMap::new();
            let mut loc_t: AHashMap<&str, u32> = AHashMap::new();
            let mut tot_s = 0usize;
            let mut tot_t = 0usize;
            for j in lo..hi {
                for w in &s_toks[j] {
                    *loc_s.entry(w.as_str()).or_insert(0) += 1;
                    tot_s += 1;
                }
                for w in &t_toks[j] {
                    *loc_t.entry(w.as_str()).or_insert(0) += 1;
                    tot_t += 1;
                }
            }
            let bs = self.src.local_burstiness(&s_toks[i], &loc_s, tot_s);
            let bt = self.tgt.local_burstiness(&t_toks[i], &loc_t, tot_t);
            out.push((bt - bs).abs());
        }
        out
    }
}

fn fit_mean_sd(xs: &[f64], floor: f64) -> (f32, f32) {
    if xs.is_empty() {
        return (0.7, floor.max(0.25) as f32);
    }
    let nf = xs.len() as f64;
    let m = xs.iter().sum::<f64>() / nf;
    let v = xs.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / nf;
    (m as f32, v.sqrt().max(floor) as f32)
}

fn norm_char_3grams(text: &str) -> AHashMap<(char, char, char), u32> {
    let collapsed: String = text
        .nfkd()
        .filter(|c| !unicode_normalization::char::is_combining_mark(*c))
        .flat_map(|c| c.to_lowercase())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let mut chars = Vec::with_capacity(collapsed.len() + 2);
    chars.push(' ');
    chars.extend(collapsed.chars());
    chars.push(' ');
    let mut m: AHashMap<(char, char, char), u32> = AHashMap::new();
    for w in chars.windows(3) {
        *m.entry((w[0], w[1], w[2])).or_insert(0) += 1;
    }
    m
}

fn heaps_beta(toks_slice: &[Vec<String>]) -> f64 {
    let n = toks_slice.len();
    if n < 6 {
        return 0.0;
    }
    let mut vocab: ahash::AHashSet<&str> = ahash::AHashSet::new();
    let mut cum_n = 0usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for (i, row) in toks_slice.iter().enumerate() {
        for w in row {
            vocab.insert(w.as_str());
        }
        cum_n += row.len();
        if i >= 1 && cum_n >= 5 && vocab.len() >= 3 {
            xs.push((cum_n as f64).ln());
            ys.push((vocab.len() as f64).ln());
        }
    }
    if xs.len() < 4 {
        return 0.0;
    }
    let nf = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / nf;
    let my = ys.iter().sum::<f64>() / nf;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..xs.len() {
        let dx = xs[i] - mx;
        num += dx * (ys[i] - my);
        den += dx * dx;
    }
    if den > 1e-8 {
        num / den
    } else {
        0.0
    }
}

fn lag_autocorr_profile(texts: &[&str]) -> [f64; 3] {
    let n = texts.len();
    if n < 6 {
        return [0.0; 3];
    }
    let vecs: Vec<(AHashMap<(char, char, char), u32>, f64)> = texts
        .iter()
        .map(|&t| {
            let m = norm_char_3grams(t);
            let n2: f64 = m.values().map(|&c| (c as f64) * (c as f64)).sum();
            (m, n2.sqrt() + 1e-12)
        })
        .collect();

    let mut out = [0.0f64; 3];
    for (li, &lag) in [1usize, 2, 3].iter().enumerate() {
        if n <= lag + 1 {
            continue;
        }
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for i in 0..(n - lag) {
            let (ref ma, na) = vecs[i];
            let (ref mb, nb) = vecs[i + lag];
            let mut dot = 0.0f64;
            for (g, &ca) in ma {
                if let Some(&cb) = mb.get(g) {
                    dot += (ca as f64) * (cb as f64);
                }
            }
            sum += dot / (na * nb);
            cnt += 1;
        }
        if cnt > 0 {
            out[li] = sum / cnt as f64;
        }
    }
    out
}

#[inline]
fn segment_info_and_ent(
    mono: &MonolingualZipfSkip,
    toks: &[String],
    raw: &str,
    clm: &FastChar4LM,
    loo_subtract: bool,
) -> (f64, f64) {
    let m = toks.len();
    let mut loc_tf: AHashMap<&str, u32> = AHashMap::new();
    if loo_subtract {
        for w in toks {
            *loc_tf.entry(w.as_str()).or_insert(0) += 1;
        }
    }
    let eff_tot = mono.tot_toks.saturating_sub(if loo_subtract { m as u64 } else { 0 }).max(1) as f64;
    let eff_v = mono.tf.len().max(1) as f64;
    let uni_den = eff_tot + eff_v;

    let mut uni_bits = 0.0f64;
    for w in toks {
        let raw_f = mono.vocab.get(w.as_str()).map(|&id| mono.tf[id as usize]).unwrap_or(0);
        let adj_f = if loo_subtract {
            raw_f.saturating_sub(loc_tf.get(w.as_str()).copied().unwrap_or(0))
        } else {
            raw_f
        };
        let p_uni = (adj_f as f64 + 0.5) / uni_den;
        uni_bits += -p_uni.log2();
    }

    let (clm_bits, _, _) = clm.score_text(raw);
    let info_total = uni_bits + 0.35 * clm_bits;
    let ent_per_tok = if m > 0 { uni_bits / m as f64 } else { 0.0 };
    (info_total, ent_per_tok)
}

#[derive(Debug, Clone, Default)]
pub struct PassageMacroMetrics {
    pub heaps_beta_delta: f64,
    pub heaps_beta_source: f64,
    pub heaps_beta_target: f64,
    pub lag_autocorr_delta: f64,
    pub lag_autocorr_source: [f64; 3],
    pub lag_autocorr_target: [f64; 3],
    pub rolling_info_drift: Vec<f64>,
    pub rolling_entropy_drift: Vec<f64>,
    pub macro_drift_score: f64,
}

/// Calibrated strictly-indirect macro passage-trend detector (`scanPassageDrift` v2.3.0+):
/// compares source vs target Heaps' law vocabulary growth, lag-1..3 autocorrelation curves,
/// and 5-verse rolling information/entropy conservation residuals.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PassageMacroCal {
    pub active_verse: bool,
    pub active_window: bool,
    pub cal_info_total: LinearCal1D,
    pub cal_ent_per_tok: LinearCal1D,
    pub cal_heaps_beta: LinearCal1D,
    pub cal_lag1_rho: LinearCal1D,
    pub cal_lag_decay: LinearCal1D,
    pub info_roll5_mu: f32,
    pub info_roll5_sd: f32,
    pub ent_roll5_mu: f32,
    pub ent_roll5_sd: f32,
}

impl PassageMacroCal {
    pub fn fit(
        ordered_pairs: &[(&str, &str)],
        profile: &IndirectZipfSkipProfile,
        src_clm: &FastChar4LM,
        tgt_clm: &FastChar4LM,
    ) -> Self {
        let n = ordered_pairs.len();
        if n < 16 || !profile.active {
            return Self::default();
        }

        // 1. Fit verse-level info_total & ent_per_tok calibration over up to 300 evenly spaced rows (with LOO)
        let cal_n = n.min(300);
        let step = n as f64 / cal_n as f64;
        let mut sx_info = Vec::with_capacity(cal_n);
        let mut ty_info = Vec::with_capacity(cal_n);
        let mut sx_ent = Vec::with_capacity(cal_n);
        let mut ty_ent = Vec::with_capacity(cal_n);
        for k in 0..cal_n {
            let idx = (k as f64 * step) as usize;
            let (s, t) = ordered_pairs[idx];
            let sw = tokenize(s);
            let tw = tokenize(t);
            let (is, es) = segment_info_and_ent(&profile.src, &sw, s, src_clm, true);
            let (it, et) = segment_info_and_ent(&profile.tgt, &tw, t, tgt_clm, true);
            sx_info.push(is);
            ty_info.push(it);
            sx_ent.push(es);
            ty_ent.push(et);
        }

        let cal_info_total = LinearCal1D::fit(&sx_info, &ty_info, 12.0);
        let cal_ent_per_tok = LinearCal1D::fit(&sx_ent, &ty_ent, 0.45);
        let mut out = Self {
            active_verse: true,
            active_window: false,
            cal_info_total,
            cal_ent_per_tok,
            info_roll5_mu: 0.7,
            info_roll5_sd: 0.45,
            ent_roll5_mu: 0.7,
            ent_roll5_sd: 0.45,
            ..Default::default()
        };

        // 2. Sample up to 24 evenly-spaced *contiguous* 20-verse windows so adjacent autocorrelation stays genuine!
        let win_len = 20usize;
        if n < win_len + 10 {
            return out;
        }
        let max_start = n - win_len;
        let n_wins = 24usize.min(max_start / 4 + 1);
        if n_wins < 8 {
            return out;
        }
        let w_step = if n_wins > 1 {
            max_start as f64 / (n_wins - 1) as f64
        } else {
            1.0
        };

        let mut g_hb_s = Vec::with_capacity(n_wins);
        let mut g_hb_t = Vec::with_capacity(n_wins);
        let mut g_r1_s = Vec::with_capacity(n_wins);
        let mut g_r1_t = Vec::with_capacity(n_wins);
        let mut g_dec_s = Vec::with_capacity(n_wins);
        let mut g_dec_t = Vec::with_capacity(n_wins);
        let mut g_info_r5 = Vec::with_capacity(n_wins);
        let mut g_ent_r5 = Vec::with_capacity(n_wins);

        for wk in 0..n_wins {
            let start = (wk as f64 * w_step).round() as usize;
            let end = (start + win_len).min(n);
            let slice = &ordered_pairs[start..end];
            let ws: Vec<&str> = slice.iter().map(|p| p.0).collect();
            let wt: Vec<&str> = slice.iter().map(|p| p.1).collect();
            let ws_toks: Vec<Vec<String>> = ws.iter().map(|&s| tokenize(s)).collect();
            let wt_toks: Vec<Vec<String>> = wt.iter().map(|&t| tokenize(t)).collect();

            g_hb_s.push(heaps_beta(&ws_toks));
            g_hb_t.push(heaps_beta(&wt_toks));

            let rs = lag_autocorr_profile(&ws);
            let rt = lag_autocorr_profile(&wt);
            g_r1_s.push(rs[0]);
            g_r1_t.push(rt[0]);
            g_dec_s.push(rs[0] - rs[2]);
            g_dec_t.push(rt[0] - rt[2]);

            let (r_info, r_ent) = out.rolling_residuals_from_tokens(
                &ws,
                &wt,
                &ws_toks,
                &wt_toks,
                profile,
                src_clm,
                tgt_clm,
            );
            g_info_r5.push(r_info.iter().copied().fold(0.0f64, f64::max));
            g_ent_r5.push(r_ent.iter().copied().fold(0.0f64, f64::max));
        }

        out.cal_heaps_beta = LinearCal1D::fit(&g_hb_s, &g_hb_t, 0.025);
        out.cal_lag1_rho = LinearCal1D::fit(&g_r1_s, &g_r1_t, 0.025);
        out.cal_lag_decay = LinearCal1D::fit(&g_dec_s, &g_dec_t, 0.025);
        let (im, isd) = fit_mean_sd(&g_info_r5, 0.25);
        let (em, esd) = fit_mean_sd(&g_ent_r5, 0.25);
        out.info_roll5_mu = im;
        out.info_roll5_sd = isd;
        out.ent_roll5_mu = em;
        out.ent_roll5_sd = esd;
        out.active_window = true;
        out
    }

    fn rolling_residuals_from_tokens(
        &self,
        sources: &[&str],
        targets: &[&str],
        s_toks: &[Vec<String>],
        t_toks: &[Vec<String>],
        profile: &IndirectZipfSkipProfile,
        src_clm: &FastChar4LM,
        tgt_clm: &FastChar4LM,
    ) -> (Vec<f64>, Vec<f64>) {
        let n = sources.len().min(targets.len()).min(s_toks.len()).min(t_toks.len());
        if n == 0 || !self.active_verse || !profile.active {
            return (vec![0.0; n], vec![0.0; n]);
        }
        let mut z_info = Vec::with_capacity(n);
        let mut z_ent = Vec::with_capacity(n);
        for i in 0..n {
            let (is, es) = segment_info_and_ent(&profile.src, &s_toks[i], sources[i], src_clm, false);
            let (it, et) = segment_info_and_ent(&profile.tgt, &t_toks[i], targets[i], tgt_clm, false);
            z_info.push(self.cal_info_total.z_res(is, it).clamp(-8.0, 8.0));
            z_ent.push(self.cal_ent_per_tok.z_res(es, et).clamp(-8.0, 8.0));
        }

        let w = n.min(5);
        let mut roll_info = Vec::with_capacity(n);
        let mut roll_ent = Vec::with_capacity(n);
        for i in 0..n {
            let lo = i.saturating_sub(2).min(n - w);
            let hi = lo + w;
            let mi = (z_info[lo..hi].iter().sum::<f64>() / w as f64).abs();
            let me = (z_ent[lo..hi].iter().sum::<f64>() / w as f64).abs();
            roll_info.push(mi);
            roll_ent.push(me);
        }
        (roll_info, roll_ent)
    }

    pub fn score_passage(
        &self,
        sources: &[&str],
        targets: &[&str],
        profile: &IndirectZipfSkipProfile,
        src_clm: &FastChar4LM,
        tgt_clm: &FastChar4LM,
    ) -> PassageMacroMetrics {
        let n = sources.len().min(targets.len());
        if n == 0 {
            return PassageMacroMetrics::default();
        }
        let s_toks: Vec<Vec<String>> = sources[..n].iter().map(|&s| tokenize(s)).collect();
        let t_toks: Vec<Vec<String>> = targets[..n].iter().map(|&t| tokenize(t)).collect();
        let (rolling_info_drift, rolling_entropy_drift) = self.rolling_residuals_from_tokens(
            &sources[..n],
            &targets[..n],
            &s_toks,
            &t_toks,
            profile,
            src_clm,
            tgt_clm,
        );

        let hb_s = heaps_beta(&s_toks);
        let hb_t = heaps_beta(&t_toks);
        let rho_s = lag_autocorr_profile(&sources[..n]);
        let rho_t = lag_autocorr_profile(&targets[..n]);

        let (heaps_beta_delta, lag_autocorr_delta) = if n < 6 {
            (0.0, 0.0)
        } else if self.active_window {
            let hz = self.cal_heaps_beta.z_res(hb_s, hb_t).abs();
            let r1z = self.cal_lag1_rho.z_res(rho_s[0], rho_t[0]).abs();
            let decz = self.cal_lag_decay.z_res(rho_s[0] - rho_s[2], rho_t[0] - rho_t[2]).abs();
            (hz, 0.67 * r1z + 0.33 * decz)
        } else {
            let hz = (hb_t - hb_s).abs() / 0.05;
            let lz = (rho_t[0] - rho_s[0]).abs() / 0.04;
            (hz, lz)
        };

        let max_r_info = rolling_info_drift.iter().copied().fold(0.0f64, f64::max);
        let max_r_ent = rolling_entropy_drift.iter().copied().fold(0.0f64, f64::max);
        let info_r5_z = ((max_r_info - self.info_roll5_mu as f64) / (self.info_roll5_sd as f64).max(0.1)).max(0.0);
        let ent_r5_z = ((max_r_ent - self.ent_roll5_mu as f64) / (self.ent_roll5_sd as f64).max(0.1)).max(0.0);
        let macro_drift_score = if n < 6 {
            0.0
        } else {
            0.30 * heaps_beta_delta + 0.25 * lag_autocorr_delta + 0.27 * info_r5_z + 0.18 * ent_r5_z
        };

        PassageMacroMetrics {
            heaps_beta_delta,
            heaps_beta_source: hb_s,
            heaps_beta_target: hb_t,
            lag_autocorr_delta,
            lag_autocorr_source: rho_s,
            lag_autocorr_target: rho_t,
            rolling_info_drift,
            rolling_entropy_drift,
            macro_drift_score,
        }
    }
}

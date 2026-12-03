use ahash::AHashMap;
use serde::{Deserialize, Serialize};

use crate::text::tokenize;

/// Simple 1D linear calibration `y_hat = intercept + slope * x`, plus residual SD.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct LinearCal1D {
    pub intercept: f32,
    pub slope: f32,
    pub sd: f32,
}

impl LinearCal1D {
    fn fit(xs: &[f64], ys: &[f64], sd_floor: f64) -> Self {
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
    fn expected(&self, x: f64) -> f64 {
        self.intercept as f64 + (self.slope as f64) * x
    }

    #[inline]
    fn z_res(&self, x: f64, y: f64) -> f64 {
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

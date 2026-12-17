use serde::{Deserialize, Serialize};

pub const N_LENSES: usize = 11;

/// Indices into the 11-lens vector:
/// Continuous two-sided fidelity lenses:
///   0: Geo (iso_profile + bidi_echo)
///   1: SubIBM (lexical_cons + entity_guard)
///   2: UOTMass (competitive 1-to-1 transport + null-sink omission/hallucination)
///   7: InfoFlu (info_mass + source-rarity-protected fluency_floor)
///   8: Triang (strictly indirect back-projection + forward-projection + symmetric reciprocal-rank echolocation)
///   9: ZipfSkip (strictly indirect in-language Zipfian rank topography + Bayesian-shrunk skip-gram C-scores)
///   10: BleuRank (strictly indirect in-language smoothed BLEU-1..4 S-anchor profile Spearman rank correlation)
/// One-sided sparse structural alarm lenses (trigger ONLY when screaming; never give positive bonus credit!):
///   3: UOTOrder (continuous diagonal order distortion)
///   4: Parity (greedy phi-max allomorph polarity/function switches)
///   5: DualAlien (length-normalized fluent-in-project / alien-in-neighborhood hallucination)
///   6: Surface (morphology-safe Edit-1 typo + Unicode numbers + punct/quote/delim + source bleed + foreign alphabet)
pub const LENS_GEO: usize = 0;
pub const LENS_SUB_IBM: usize = 1;
pub const LENS_UOT_MASS: usize = 2;
pub const LENS_UOT_ORDER: usize = 3;
pub const LENS_PARITY: usize = 4;
pub const LENS_DUAL_ALIEN: usize = 5;
pub const LENS_SURFACE: usize = 6;
pub const LENS_INFO_FLU: usize = 7;
pub const LENS_TRIANG: usize = 8;
pub const LENS_ZIPF_SKIP: usize = 9;
pub const LENS_BLEU_RANK: usize = 10;

const SD_FLOORS: [f64; N_LENSES] = [0.25, 0.25, 0.20, 0.04, 0.22, 0.14, 0.22, 0.25, 0.06, 0.22, 0.14];

#[inline]
fn is_sparse_alarm(l: usize) -> bool {
    matches!(l, LENS_UOT_ORDER | LENS_PARITY | LENS_DUAL_ALIEN | LENS_SURFACE)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalRow {
    /// 5D source-difficulty vector: `[src_log_words, src_log_bits, src_top1_sim, src_top5_sim, src_mean_idf]`
    pub diff: [f64; 5],
    pub lenses: [f64; N_LENSES],
}

/// Cold-Start-Safe Guide-Star Localized Conformal Calibrator + Immunological Tail Combiner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuideStarCalibrator {
    pub rows: Vec<CalRow>,
    pub is_cold_start: bool,
    pub d_mu: [f64; 5],
    pub d_sd: [f64; 5],
    pub g_mu: [f64; N_LENSES],
    pub g_sd: [f64; N_LENSES],
    pub z_diff: Vec<[f64; 5]>,
    pub cal_scores: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct CalibratedResult {
    pub residual: f64,
    pub total: f64,
    pub conformal_p: f64,
    pub lens_z: [f64; N_LENSES],
}

impl GuideStarCalibrator {
    pub fn fit(rows: Vec<CalRow>, is_cold_start: bool) -> Self {
        let n = rows.len();
        let mut d_mu = [0.0f64; 5];
        let mut d_sd = [1.0f64; 5];
        let mut g_mu = [0.0f64; N_LENSES];
        let mut g_sd = SD_FLOORS;

        if n >= 4 {
            let nf = n as f64;
            for j in 0..5 {
                let m = rows.iter().map(|r| r.diff[j]).sum::<f64>() / nf;
                let s = (rows.iter().map(|r| (r.diff[j] - m).powi(2)).sum::<f64>() / nf).sqrt();
                d_mu[j] = m;
                d_sd[j] = if s > 1e-5 { s } else { 1.0 };
            }
            for l in 0..N_LENSES {
                let m = rows.iter().map(|r| r.lenses[l]).sum::<f64>() / nf;
                let s = (rows.iter().map(|r| (r.lenses[l] - m).powi(2)).sum::<f64>() / nf).sqrt();
                g_mu[l] = m;
                g_sd[l] = s.max(SD_FLOORS[l]);
            }
        }

        let z_diff: Vec<[f64; 5]> = rows
            .iter()
            .map(|r| {
                let mut z = [0.0f64; 5];
                for j in 0..5 {
                    z[j] = (r.diff[j] - d_mu[j]) / d_sd[j];
                }
                z
            })
            .collect();

        let mut cal = Self {
            rows,
            is_cold_start,
            d_mu,
            d_sd,
            g_mu,
            g_sd,
            z_diff,
            cal_scores: Vec::new(),
        };

        let mut cal_scores = Vec::with_capacity(n);
        for i in 0..n {
            let diff = cal.rows[i].diff;
            let lenses = cal.rows[i].lenses;
            let (z, _, _) = cal.local_z_and_weights(&diff, &lenses, Some(i));
            cal_scores.push(cal.combine_residual_z(&z, 0.0, 0.0));
        }
        cal.cal_scores = cal_scores;
        cal
    }

    fn local_z_and_weights(
        &self,
        diff: &[f64; 5],
        lenses: &[f64; N_LENSES],
        exclude_idx: Option<usize>,
    ) -> ([f64; N_LENSES], Vec<f64>, f64) {
        let n = self.rows.len();
        let mut mu = self.g_mu;
        let mut sd = self.g_sd;
        let mut weights = Vec::new();
        let mut w_sum = 0.0f64;

        if n >= 16 {
            let mut zd = [0.0f64; 5];
            for j in 0..5 {
                zd[j] = (diff[j] - self.d_mu[j]) / self.d_sd[j];
            }
            weights.resize(n, 0.0);
            let inv_2sig2 = 1.0 / (2.0 * 1.55 * 1.55);
            for i in 0..n {
                if exclude_idx == Some(i) {
                    continue;
                }
                let zi = &self.z_diff[i];
                let mut d2 = 0.0;
                for j in 0..5 {
                    let dj = zd[j] - zi[j];
                    d2 += dj * dj;
                }
                let w = (-d2 * inv_2sig2).exp();
                weights[i] = w;
                w_sum += w;
            }
            if w_sum > 1e-5 {
                let shrink = w_sum / (w_sum + 10.0);
                for l in 0..N_LENSES {
                    // Sparse event-driven alarms stay globally calibrated so small local pockets don't overfit
                    if l == LENS_PARITY || l == LENS_SURFACE || l == LENS_DUAL_ALIEN {
                        continue;
                    }
                    let mut m = 0.0;
                    for i in 0..n {
                        m += weights[i] * self.rows[i].lenses[l];
                    }
                    m /= w_sum;
                    let mut v = 0.0;
                    for i in 0..n {
                        let dl = self.rows[i].lenses[l] - m;
                        v += weights[i] * dl * dl;
                    }
                    let s_loc = (v / w_sum).sqrt();
                    mu[l] = shrink * m + (1.0 - shrink) * self.g_mu[l];
                    sd[l] = (shrink * s_loc + (1.0 - shrink) * self.g_sd[l]).max(SD_FLOORS[l]);
                }
            }
        }

        let mut z = [0.0f64; N_LENSES];
        for l in 0..N_LENSES {
            let raw_z = (lenses[l] - mu[l]) / sd[l];
            // One-sided alarms can NEVER grant positive bonus credit for having fewer words (fixes omit/trunc inversion!)
            z[l] = if is_sparse_alarm(l) {
                raw_z.clamp(-8.0, 0.0)
            } else {
                raw_z.clamp(-8.0, 3.5)
            };
        }
        (z, weights, w_sum)
    }

    fn combine_residual_z(&self, z: &[f64; N_LENSES], clone_pen: f64, rep_pen: f64) -> f64 {
        // Two-sided continuous fidelity consensus weights (Geo, SubIBM, UOTMass, InfoFlu).
        // Continuous lenses accumulate freely (so multi-lens failures like wrong_verse / omit_half dominate);
        // sparse event alarms (UOTOrder, Parity, DualAlien, Surface) are soft-saturated so a single noisy
        // quirk on a clean verse can NEVER emit a -6 cliff that overrides strong semantic agreement!
        let w_cont: [f64; N_LENSES] = if self.is_cold_start {
            [0.28, 0.00, 0.42, 0.00, 0.00, 0.00, 0.00, 0.00, 0.22, 0.08, 0.12]
        } else {
            [0.17, 0.24, 0.21, 0.00, 0.00, 0.00, 0.00, 0.11, 0.14, 0.13, 0.13]
        };

        let active_alarm: [bool; N_LENSES] = if self.is_cold_start {
            [true, false, true, true, false, true, true, false, true, true, true]
        } else {
            [true, true, true, true, true, true, true, true, true, true, true]
        };

        let mut consensus = 0.0f64;
        let mut w_sum = 0.0f64;
        for l in 0..N_LENSES {
            if w_cont[l] > 0.0 {
                consensus += w_cont[l] * z[l];
                w_sum += w_cont[l];
            }
        }
        if w_sum > 0.0 {
            consensus /= w_sum;
        }

        // Immunological sparse-tail energy: catches any single screaming lens without sum-dilution,
        // while soft-saturating sparse-alarm spikes (cap ~2.4) so one rare surface quirk never beats a wrong verse.
        let mut tail_sq = 0.0f64;
        let mut worst_neg = 0.0f64;
        for l in 0..N_LENSES {
            if !active_alarm[l] {
                continue;
            }
            let sparse = is_sparse_alarm(l);
            let thr = if sparse { 1.15 } else { 1.40 };
            let raw_neg = (-z[l] - thr).max(0.0);
            let eff_neg = if sparse {
                2.5 * (1.0 - (-raw_neg / 2.5).exp())
            } else {
                raw_neg
            };
            let scale = if sparse { 1.05 } else { 0.85 };
            tail_sq += (scale * eff_neg) * (scale * eff_neg);
            let capped_z = if sparse { (-z[l]).min(3.6) } else { -z[l] };
            if capped_z > worst_neg {
                worst_neg = capped_z;
            }
        }
        let tail_pen = 0.50 * tail_sq.sqrt() + 0.25 * (worst_neg - 1.85).max(0.0);
        // Scale clone_pen & rep_pen (~0.35) to match 1-SD z-score units (v1.2 total has SD ~2.8-3.0).
        consensus - tail_pen + 0.35 * clone_pen + 0.45 * rep_pen
    }

    pub fn score(
        &self,
        diff: &[f64; 5],
        lenses: &[f64; N_LENSES],
        base_total: f64,
        clone_pen: f64,
        rep_pen: f64,
    ) -> CalibratedResult {
        let (z, weights, w_sum) = self.local_z_and_weights(diff, lenses, None);
        let residual = self.combine_residual_z(&z, clone_pen, rep_pen);

        let conformal_p = if !weights.is_empty() && self.cal_scores.len() == weights.len() && w_sum > 1e-6 {
            let mut num = 1.0f64;
            let den = 1.0 + w_sum;
            for (i, &w) in weights.iter().enumerate() {
                if self.cal_scores[i] <= residual {
                    num += w;
                }
            }
            (num / den).clamp(0.0, 1.0)
        } else {
            0.5
        };

        let mut z_glob = [0.0f64; N_LENSES];
        for l in 0..N_LENSES {
            let raw_z = (lenses[l] - self.g_mu[l]) / self.g_sd[l];
            z_glob[l] = if is_sparse_alarm(l) {
                raw_z.clamp(-8.0, 0.0)
            } else {
                raw_z.clamp(-8.0, 4.5)
            };
        }

        // Within-verse candidate ranking score (`total`):
        // - Normal regime (n >= 80): build additively on v1.2's proven continuous register/fluency backbone
        //   (`base_total`) plus competitive UOTMass alignment and soft-bounded sparse structural alarms.
        // - Cold-start regime (n < 80): v1.2 zeros out lexical/entity/order, so rely on Geo + UOTMass + alarms.
        let total = if self.is_cold_start {
            self.combine_residual_z(&z_glob, clone_pen, rep_pen)
        } else {
            let uot_ord_pen = {
                let x = (-z_glob[LENS_UOT_ORDER] - 1.35).max(0.0);
                1.8 * (1.0 - (-x / 2.2).exp())
            };
            let par_pen = {
                let x = (-z_glob[LENS_PARITY] - 1.35).max(0.0);
                1.6 * (1.0 - (-x / 2.2).exp())
            };
            let surf_pen = {
                let x = (-z_glob[LENS_SURFACE] - 1.55).max(0.0);
                1.5 * (1.0 - (-x / 2.2).exp())
            };
            let dual_pen = {
                let x = (-z_glob[LENS_DUAL_ALIEN] - 1.55).max(0.0);
                1.1 * (1.0 - (-x / 2.2).exp())
            };
            base_total
                + 0.48 * z_glob[LENS_UOT_MASS]
                + 0.28 * z_glob[LENS_TRIANG]
                + 0.25 * z_glob[LENS_ZIPF_SKIP]
                + 0.18 * z_glob[LENS_BLEU_RANK]
                - (uot_ord_pen + par_pen + surf_pen + dual_pen)
        };

        CalibratedResult {
            residual,
            total,
            conformal_p,
            lens_z: z,
        }
    }
}

use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};

use crate::chrf::chrf_pp;
use crate::scorer_v12::{FastIsoV12, ScoreBreakdown};
use crate::text::{casefold, reconstruct_spans, split_surface_spans, tokenize, unique_ordered};
use crate::tfidf::TfidfMatrix;

const STOP_EN: &[&str] = &[
    "the", "and", "of", "to", "in", "that", "he", "for", "it", "with", "as", "his", "on", "be",
    "at", "by", "i", "this", "had", "not", "are", "but", "from", "or", "have", "an", "they",
    "which", "one", "you", "were", "her", "all", "she", "there", "would", "their", "we", "him",
    "been", "has", "when", "who", "will", "no", "if", "out", "so", "said", "what", "up", "its",
    "about", "into", "than", "them", "can", "only", "other", "new", "some", "could", "these",
    "two", "may", "then", "do", "my", "your", "is", "was", "a", "me", "us", "our", "also", "did",
    "shall", "unto", "thee", "thou", "thy", "ye",
];

fn is_stop_en(w: &str) -> bool {
    STOP_EN.contains(&w)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlossaryTarget {
    pub term: String,
    pub prob: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlossaryHint {
    pub source_term: String,
    pub targets: Vec<GlossaryTarget>,
    pub idf: f64,
    pub locked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlossaryOptions {
    pub max_terms: usize,
    pub min_df: u32,
    pub min_prob: f64,
    pub passage_locks: AHashMap<String, String>,
}

impl Default for GlossaryOptions {
    fn default() -> Self {
        Self {
            max_terms: 8,
            min_df: 3,
            min_prob: 0.22,
            passage_locks: AHashMap::new(),
        }
    }
}

pub fn extract_verse_glossary(
    scorer: &FastIsoV12,
    source: &str,
    opts: &GlossaryOptions,
) -> Vec<GlossaryHint> {
    let Some(ref ibm) = scorer.ibm1 else {
        return Vec::new();
    };
    let st = unique_ordered(&tokenize(source));
    let mut hints = Vec::new();

    for s in st {
        if s.chars().count() < 3 || is_stop_en(&s) {
            continue;
        }
        if let Some(locked_t) = opts.passage_locks.get(&s) {
            hints.push(GlossaryHint {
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
        if ibm.src_df.get(s.as_str()).copied().unwrap_or(0) < opts.min_df {
            continue;
        }
        let top_t = ibm.t_given_s.top_targets(&s);
        if top_t.is_empty() {
            continue;
        }
        let mut scored: Vec<(String, f64, f64)> = Vec::new();
        for (t, p_ts) in top_t {
            if t == "<NULL>" || p_ts < opts.min_prob {
                continue;
            }
            let p_st = ibm.s_given_t.prob(t, &s);
            let mut_conf = (p_ts * p_st.max(0.05)).sqrt();
            if mut_conf >= 0.18 {
                scored.push((t.to_string(), p_ts, mut_conf));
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
        let idf = ibm.src_idf.get(s.as_str()).copied().unwrap_or(3.0) as f64;
        hints.push(GlossaryHint {
            source_term: s,
            targets: top2,
            idf,
            locked: false,
        });
    }

    hints.sort_by(|a, b| {
        b.locked
            .cmp(&a.locked)
            .then_with(|| {
                let sa = a.idf * a.targets.first().map(|t| t.prob).unwrap_or(0.0);
                let sb = b.idf * b.targets.first().map(|t| t.prob).unwrap_or(0.0);
                sb.partial_cmp(&sa).unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    hints.truncate(opts.max_terms);
    hints
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenFlag {
    pub token_index: usize,
    pub token: String,
    pub score: f64,
    /// Optional human-readable anomaly reason (v2.0+ trust-calibrated localization).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MissingTerm {
    pub source_term: String,
    pub expected_target: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpanAnomalyReport {
    pub engine_version: String,
    pub base_score: f64,
    pub worst_span_idx: Option<(usize, usize)>,
    pub worst_span_text: String,
    pub worst_span_gain: f64,
    pub masked_template: String,
    /// Doppler-only safe mask template (only masks verified foreign tokens, never rare OOV words).
    pub safe_masked_template: Option<String>,
    pub missing_terms: Vec<MissingTerm>,
    pub foreign_tokens: Vec<TokenFlag>,
    pub seam_spikes: Vec<TokenFlag>,
}

pub fn localize_anomalous_spans(
    scorer: &FastIsoV12,
    source: &str,
    candidate: &str,
    max_window: usize,
) -> SpanAnomalyReport {
    let (toks, seps) = split_surface_spans(candidate);
    let n = toks.len();
    if n < 3 {
        let bd0 = scorer.score_batch(source, &[candidate]).into_iter().next().unwrap();
        return SpanAnomalyReport {
            engine_version: scorer.engine_version.clone(),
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

    let mut windows: Vec<(usize, usize)> = Vec::new();
    let mut variants: Vec<String> = Vec::with_capacity(1 + 2 * n);
    variants.push(candidate.to_string());

    for i in 0..n {
        windows.push((i, i + 1));
        let mut vt = Vec::with_capacity(n - 1);
        vt.extend_from_slice(&toks[..i]);
        vt.extend_from_slice(&toks[i + 1..]);
        let mut vs = Vec::with_capacity(n);
        vs.extend_from_slice(&seps[..i]);
        vs.push(if i > 0 { seps[i].clone() } else { String::new() });
        vs.extend_from_slice(&seps[i + 2..]);
        variants.push(reconstruct_spans(&vt, &vs));
    }
    if max_window >= 2 && n >= 5 {
        for i in 0..(n - 1) {
            windows.push((i, i + 2));
            let mut vt = Vec::with_capacity(n - 2);
            vt.extend_from_slice(&toks[..i]);
            vt.extend_from_slice(&toks[i + 2..]);
            let mut vs = Vec::with_capacity(n - 1);
            vs.extend_from_slice(&seps[..i]);
            vs.push(if i > 0 { seps[i].clone() } else { String::new() });
            vs.extend_from_slice(&seps[i + 3..]);
            variants.push(reconstruct_spans(&vt, &vs));
        }
    }

    let var_refs: Vec<&str> = variants.iter().map(|s| s.as_str()).collect();
    let bds = scorer.score_batch(source, &var_refs);
    let base_score = bds[0].total;

    let w_toks_cf: Vec<String> = toks.iter().map(|t| casefold(t)).collect();
    let seams = scorer.tgt_wlm.seam_surprisals(&w_toks_cf);
    let mut tok_seam = vec![0.0f64; n];
    for (i, &s) in seams.iter().enumerate() {
        if i < n {
            tok_seam[i] += 0.5 * s;
        }
        if i >= 1 && i - 1 < n {
            tok_seam[i - 1] += 0.5 * s;
        }
    }
    let sm_mu = tok_seam.iter().sum::<f64>() / n as f64;
    let sm_sd = (tok_seam.iter().map(|&x| (x - sm_mu) * (x - sm_mu)).sum::<f64>() / n as f64).sqrt() + 1e-6;
    let seam_z: Vec<f64> = tok_seam.iter().map(|&x| (x - sm_mu) / sm_sd).collect();

    let st = unique_ordered(&tokenize(source));
    let s_set: AHashSet<&str> = st.iter().map(|s| s.as_str()).collect();
    let t_set: AHashSet<&str> = w_toks_cf.iter().map(|s| s.as_str()).collect();

    let mut foreign_tokens: Vec<TokenFlag> = Vec::new();
    let mut missing_terms: Vec<MissingTerm> = Vec::new();
    let mut tok_forgn = vec![0.0f64; n];

    if let Some(ref ibm) = scorer.ibm1 {
        for (i, tw) in w_toks_cf.iter().enumerate() {
            if ibm.tgt_df.get(tw.as_str()).copied().unwrap_or(0) >= 4 {
                let conf = ibm.s_given_t.best_conf_for(tw);
                let have = if let Some((_, row)) = ibm.s_given_t.get_row(tw) {
                    s_set
                        .iter()
                        .map(|&sw| ibm.s_given_t.lookup_in_row(row, sw))
                        .fold(0.0f64, f64::max)
                } else {
                    0.0
                };
                let fg = conf - have;
                tok_forgn[i] = fg;
                if fg > 0.30 {
                    foreign_tokens.push(TokenFlag {
                        token_index: i,
                        token: toks[i].clone(),
                        score: fg,
                        reason: None,
                    });
                }
            }
        }
        for h in extract_verse_glossary(scorer, source, &GlossaryOptions::default()) {
            if let Some(first) = h.targets.first() {
                let any_exact = h.targets.iter().any(|t| t_set.contains(t.term.as_str()));
                if !any_exact {
                    let pref: String = first.term.chars().take(4).collect();
                    if !t_set.iter().any(|tw| tw.starts_with(pref.as_str())) {
                        missing_terms.push(MissingTerm {
                            source_term: h.source_term,
                            expected_target: first.term.clone(),
                        });
                    }
                }
            }
        }
    }

    let mut best_win = (0usize, 1usize);
    let mut best_anom = f64::NEG_INFINITY;
    for (idx_w, &(a, b)) in windows.iter().enumerate() {
        let bd = &bds[idx_w + 1];
        let d_core = (bd.iso_profile - bds[0].iso_profile)
            + (bd.bidi_echo - bds[0].bidi_echo)
            + (bd.lexical_cons - bds[0].lexical_cons)
            + (bd.fluency_floor - bds[0].fluency_floor)
            + 0.5 * (bd.rep_penalty - bds[0].rep_penalty);
        let len_w = (b - a) as f64;
        let fg_mean = tok_forgn[a..b].iter().sum::<f64>() / len_w;
        let sm_mean = seam_z[a..b].iter().sum::<f64>() / len_w;
        let anom = d_core
            + 1.5 * fg_mean
            + 0.35 * (sm_mean - 0.8).max(0.0)
            - if b - a == 2 { 0.12 } else { 0.0 };
        if anom > best_anom {
            best_anom = anom;
            best_win = (a, b);
        }
    }

    let (a, b) = best_win;
    let mut span_seps = Vec::with_capacity(b - a + 1);
    span_seps.push(String::new());
    if b > a + 1 {
        span_seps.extend_from_slice(&seps[a + 1..b]);
    }
    span_seps.push(String::new());
    let span_txt = reconstruct_spans(&toks[a..b], &span_seps).trim().to_string();

    let mut masked_toks = Vec::with_capacity(n - (b - a) + 1);
    masked_toks.extend_from_slice(&toks[..a]);
    masked_toks.push("[___]".to_string());
    masked_toks.extend_from_slice(&toks[b..]);
    let mut masked_seps = Vec::with_capacity(masked_toks.len() + 1);
    masked_seps.extend_from_slice(&seps[..a + 1]);
    masked_seps.extend_from_slice(&seps[b..]);
    let masked_tpl = reconstruct_spans(&masked_toks, &masked_seps);

    foreign_tokens.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap_or(std::cmp::Ordering::Equal));

    // Safe Doppler-only mask template (only if top foreign token has df >= 5 & fg > 0.40)
    let safe_masked_template = foreign_tokens.first().and_then(|ft| {
        let df_ok = scorer
            .ibm1
            .as_ref()
            .map(|ibm| ibm.tgt_df.get(w_toks_cf[ft.token_index].as_str()).copied().unwrap_or(0) >= 5)
            .unwrap_or(false);
        if df_ok && ft.score > 0.40 {
            let i = ft.token_index;
            let mut mt = toks.clone();
            mt[i] = "[___]".to_string();
            Some(reconstruct_spans(&mt, &seps))
        } else {
            None
        }
    });

    let mut seam_spikes: Vec<TokenFlag> = seam_z
        .iter()
        .enumerate()
        .filter(|(_, &z)| z > 1.0)
        .map(|(i, &z)| TokenFlag {
            token_index: i,
            token: toks[i].clone(),
            score: z,
            reason: None,
        })
        .collect();
    seam_spikes.sort_by(|x, y| y.score.partial_cmp(&x.score).unwrap_or(std::cmp::Ordering::Equal));
    seam_spikes.truncate(3);

    foreign_tokens.truncate(3);
    missing_terms.truncate(4);

    SpanAnomalyReport {
        engine_version: scorer.engine_version.clone(),
        base_score,
        worst_span_idx: Some(best_win),
        worst_span_text: span_txt,
        worst_span_gain: best_anom,
        masked_template: masked_tpl,
        safe_masked_template,
        missing_terms,
        foreign_tokens,
        seam_spikes,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PickBestOptions {
    /// Weight on FastIso z-score vs MBR consensus z-score (default `0.45`, i.e. 45% Iso / 55% MBR).
    pub iso_weight: f64,
    /// Enable multi-draft lattice span stitching on CPU (default `false`).
    pub stitch: bool,
    /// Enable monotonic CPU glossary swaps for Doppler-foreign tokens (default `true`).
    pub glossary_swap: bool,
    /// Maximum greedy CPU edits when `stitch` or `glossary_swap` is enabled (default `3`).
    pub max_edits: usize,
    /// Minimum donor draft support for a lattice span proposal (default `2`).
    pub min_support: usize,
}

impl Default for PickBestOptions {
    fn default() -> Self {
        Self {
            iso_weight: 0.45,
            stitch: false,
            glossary_swap: true,
            max_edits: 3,
            min_support: 2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateRank {
    pub index: usize,
    pub text: String,
    pub combined_score: f64,
    pub mbr_score: f64,
    pub breakdown: ScoreBreakdown,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PickBestResult {
    pub engine_version: String,
    pub best_text: String,
    pub best_index: usize,
    pub edits_applied: usize,
    pub final_breakdown: ScoreBreakdown,
    pub ranked: Vec<CandidateRank>,
}

/// Simple token-level LCS diff opcodes: `(is_equal, i1, i2, j1, j2)`.
fn lcs_diff_opcodes(a: &[String], b: &[String]) -> Vec<(bool, usize, usize, usize, usize)> {
    let m = a.len();
    let n = b.len();
    let mut dp = vec![vec![0u16; n + 1]; m + 1];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            if a[i] == b[j] {
                dp[i][j] = dp[i + 1][j + 1] + 1;
            } else {
                dp[i][j] = dp[i + 1][j].max(dp[i][j + 1]);
            }
        }
    }
    let mut matches: Vec<(usize, usize)> = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < m && j < n {
        if a[i] == b[j] {
            matches.push((i, j));
            i += 1;
            j += 1;
        } else if dp[i + 1][j] >= dp[i][j + 1] {
            i += 1;
        } else {
            j += 1;
        }
    }
    let mut ops = Vec::new();
    let (mut ai, mut bi) = (0usize, 0usize);
    let mut k = 0usize;
    while k < matches.len() {
        let (mi, mj) = matches[k];
        if ai < mi || bi < mj {
            ops.push((false, ai, mi, bi, mj));
        }
        let mut eq_end = k + 1;
        while eq_end < matches.len()
            && matches[eq_end].0 == matches[eq_end - 1].0 + 1
            && matches[eq_end].1 == matches[eq_end - 1].1 + 1
        {
            eq_end += 1;
        }
        let (ei, ej) = (matches[eq_end - 1].0 + 1, matches[eq_end - 1].1 + 1);
        ops.push((true, mi, ei, mj, ej));
        ai = ei;
        bi = ej;
        k = eq_end;
    }
    if ai < m || bi < n {
        ops.push((false, ai, m, bi, n));
    }
    ops
}

fn normalize_spaces(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn pool_mbr(cand: &str, pool: &[&str]) -> f64 {
    if pool.is_empty() {
        return 0.0;
    }
    pool.iter().map(|&p| chrf_pp(cand, p)).sum::<f64>() / pool.len() as f64
}

pub fn pick_best(
    scorer: &FastIsoV12,
    source: &str,
    candidates: &[&str],
    opts: &PickBestOptions,
) -> PickBestResult {
    let valid: Vec<(usize, &str)> = candidates
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| {
            let trimmed = c.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some((i, trimmed))
            }
        })
        .collect();

    if valid.is_empty() {
        let bd = scorer.score_batch(source, &[""]).into_iter().next().unwrap();
        return PickBestResult {
            engine_version: scorer.engine_version.clone(),
            best_text: String::new(),
            best_index: 0,
            edits_applied: 0,
            final_breakdown: bd,
            ranked: Vec::new(),
        };
    }

    let valid_strs: Vec<&str> = valid.iter().map(|&(_, s)| s).collect();
    let bds0 = scorer.score_batch(source, &valid_strs);

    if valid.len() == 1 {
        let (orig_idx, txt) = valid[0];
        let bd = bds0[0].clone();
        return PickBestResult {
            engine_version: scorer.engine_version.clone(),
            best_text: txt.to_string(),
            best_index: orig_idx,
            edits_applied: 0,
            final_breakdown: bd.clone(),
            ranked: vec![CandidateRank {
                index: orig_idx,
                text: txt.to_string(),
                combined_score: bd.total,
                mbr_score: 100.0,
                breakdown: bd,
            }],
        };
    }

    let k = valid.len();
    let iso0: Vec<f64> = bds0.iter().map(|b| b.total).collect();
    let mut mbr0 = vec![0.0f64; k];
    for i in 0..k {
        let mut s = 0.0f64;
        for j in 0..k {
            if i != j {
                s += chrf_pp(valid_strs[i], valid_strs[j]);
            }
        }
        mbr0[i] = s / (k - 1) as f64;
    }

    let iso_mu = iso0.iter().sum::<f64>() / k as f64;
    let iso_sd = (iso0.iter().map(|&x| (x - iso_mu) * (x - iso_mu)).sum::<f64>() / k as f64).sqrt() + 1e-6;
    let mbr_mu = mbr0.iter().sum::<f64>() / k as f64;
    let mbr_sd = (mbr0.iter().map(|&x| (x - mbr_mu) * (x - mbr_mu)).sum::<f64>() / k as f64).sqrt() + 1e-6;

    let w_iso = opts.iso_weight.clamp(0.0, 1.0);
    let obj = |iso_val: f64, mbr_val: f64| -> f64 {
        w_iso * ((iso_val - iso_mu) / iso_sd) + (1.0 - w_iso) * ((mbr_val - mbr_mu) / mbr_sd)
    };

    let mut ranked: Vec<CandidateRank> = (0..k)
        .map(|i| CandidateRank {
            index: valid[i].0,
            text: valid_strs[i].to_string(),
            combined_score: obj(iso0[i], mbr0[i]),
            mbr_score: mbr0[i],
            breakdown: bds0[i].clone(),
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.combined_score
            .partial_cmp(&a.combined_score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let best_orig_idx = ranked[0].index;
    let mut cur_text = ranked[0].text.clone();
    let mut cur_obj = ranked[0].combined_score;
    let mut cur_bd = ranked[0].breakdown.clone();
    let mut edits_applied = 0usize;

    if opts.stitch || opts.glossary_swap {
        let donor_count = k.min(10).max(4).min(k);
        let donors: Vec<&str> = ranked[1..donor_count].iter().map(|r| r.text.as_str()).collect();

        for _ in 0..opts.max_edits {
            let (b_toks, b_seps) = split_surface_spans(&cur_text);
            if b_toks.len() < 3 {
                break;
            }
            let b_cf: Vec<String> = b_toks.iter().map(|t| casefold(t)).collect();
            let mut seen: AHashSet<String> = AHashSet::new();
            seen.insert(cur_text.clone());
            let mut cand_texts: Vec<String> = Vec::new();

            if opts.stitch && !donors.is_empty() {
                let mut prop_counts: AHashMap<(usize, usize, String), usize> = AHashMap::new();
                for &donor in &donors {
                    let (d_toks, d_seps) = split_surface_spans(donor);
                    let d_cf: Vec<String> = d_toks.iter().map(|t| casefold(t)).collect();
                    for (is_eq, i1, i2, j1, j2) in lcs_diff_opcodes(&b_cf, &d_cf) {
                        if is_eq || (i2 - i1) > 4 || (j2 - j1) > 4 {
                            continue;
                        }
                        if i1 < i2 && j1 < j2 {
                            let mut sp = Vec::with_capacity(j2 - j1 + 1);
                            sp.push(String::new());
                            if j2 > j1 + 1 {
                                sp.extend_from_slice(&d_seps[j1 + 1..j2]);
                            }
                            sp.push(String::new());
                            let rep = reconstruct_spans(&d_toks[j1..j2], &sp);
                            *prop_counts.entry((i1, i2, rep)).or_insert(0) += 1;
                        } else if i1 == i2 && (j2 - j1) <= 2 {
                            let mut sp = Vec::with_capacity(j2 - j1 + 1);
                            sp.push(String::new());
                            if j2 > j1 + 1 {
                                sp.extend_from_slice(&d_seps[j1 + 1..j2]);
                            }
                            sp.push(String::new());
                            let rep = reconstruct_spans(&d_toks[j1..j2], &sp);
                            *prop_counts.entry((i1, i1, rep)).or_insert(0) += 1;
                        } else if j1 == j2 && (i2 - i1) <= 2 {
                            *prop_counts.entry((i1, i2, String::new())).or_insert(0) += 1;
                        }
                    }
                }
                let mut props: Vec<((usize, usize, String), usize)> = prop_counts.into_iter().collect();
                props.sort_by(|a, b| b.1.cmp(&a.1));
                for ((i1, i2, rep), cnt) in props.into_iter().take(24) {
                    if cnt < opts.min_support {
                        continue;
                    }
                    let raw_new = if i1 == i2 {
                        let mut nt = Vec::with_capacity(b_toks.len() + 1);
                        nt.extend_from_slice(&b_toks[..i1]);
                        nt.push(rep);
                        nt.extend_from_slice(&b_toks[i1..]);
                        let mut ns = Vec::with_capacity(b_seps.len() + 1);
                        ns.extend_from_slice(&b_seps[..i1 + 1]);
                        ns.push(" ".to_string());
                        ns.extend_from_slice(&b_seps[i1 + 1..]);
                        reconstruct_spans(&nt, &ns)
                    } else if rep.is_empty() {
                        let mut nt = Vec::with_capacity(b_toks.len() - (i2 - i1));
                        nt.extend_from_slice(&b_toks[..i1]);
                        nt.extend_from_slice(&b_toks[i2..]);
                        let mut ns = Vec::with_capacity(b_seps.len() - (i2 - i1));
                        ns.extend_from_slice(&b_seps[..i1]);
                        ns.push(if i1 > 0 { b_seps[i1].clone() } else { String::new() });
                        ns.extend_from_slice(&b_seps[i2 + 1..]);
                        reconstruct_spans(&nt, &ns)
                    } else {
                        let mut nt = Vec::with_capacity(b_toks.len() - (i2 - i1) + 1);
                        nt.extend_from_slice(&b_toks[..i1]);
                        nt.push(rep);
                        nt.extend_from_slice(&b_toks[i2..]);
                        let mut ns = Vec::with_capacity(nt.len() + 1);
                        ns.extend_from_slice(&b_seps[..i1 + 1]);
                        ns.extend_from_slice(&b_seps[i2..]);
                        reconstruct_spans(&nt, &ns)
                    };
                    let cleaned = normalize_spaces(&raw_new);
                    if !cleaned.is_empty() && seen.insert(cleaned.clone()) {
                        cand_texts.push(cleaned);
                    }
                }
            }

            if opts.glossary_swap && scorer.ibm1.is_some() {
                let rep_anom = localize_anomalous_spans(scorer, source, &cur_text, 1);
                if let Some(ft) = rep_anom.foreign_tokens.first() {
                    let f_idx = ft.token_index;
                    for mt in rep_anom.missing_terms.iter().take(2) {
                        let mut nt = b_toks.clone();
                        nt[f_idx] = mt.expected_target.clone();
                        let cleaned = normalize_spaces(&reconstruct_spans(&nt, &b_seps));
                        if !cleaned.is_empty() && seen.insert(cleaned.clone()) {
                            cand_texts.push(cleaned);
                        }
                    }
                }
            }

            if cand_texts.is_empty() {
                break;
            }
            let c_refs: Vec<&str> = cand_texts.iter().map(|s| s.as_str()).collect();
            let bds = scorer.score_batch(source, &c_refs);
            let mut best_c_obj = cur_obj;
            let mut best_c_idx: Option<usize> = None;
            for (idx, bd) in bds.iter().enumerate() {
                let m_val = pool_mbr(&cand_texts[idx], &valid_strs);
                let c_obj = obj(bd.total, m_val);
                if c_obj > best_c_obj + 0.04 && bd.total >= cur_bd.total - 0.15 {
                    best_c_obj = c_obj;
                    best_c_idx = Some(idx);
                }
            }
            if let Some(bi) = best_c_idx {
                cur_text = cand_texts[bi].clone();
                cur_obj = best_c_obj;
                cur_bd = bds[bi].clone();
                edits_applied += 1;
            } else {
                break;
            }
        }
    }

    PickBestResult {
        engine_version: scorer.engine_version.clone(),
        best_text: cur_text,
        best_index: best_orig_idx,
        edits_applied,
        final_breakdown: cur_bd,
        ranked,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TermSplit {
    pub source_word: String,
    pub dominant_target: String,
    pub form_counts: AHashMap<String, usize>,
    pub verse_indices: Vec<usize>,
    pub missing_indices: Vec<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeamGap {
    pub left_index: usize,
    pub right_index: usize,
    pub gap: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PassageDriftReport {
    pub engine_version: String,
    pub mean_verse_iso: f64,
    pub mean_win3_iso: f64,
    pub transition_iso: f64,
    pub term_consistency_rate: f64,
    pub term_splits: Vec<TermSplit>,
    pub flagged_verses: Vec<usize>,
    pub verse_iso_scores: Vec<f64>,
    pub worst_seams: Vec<SeamGap>,
    /// Multi-scale `W=1` + `W=3` context-shunted verse scores (v2.0+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shunted_verse_scores: Option<Vec<f64>>,
    /// Adjacent-neighbor target bleed excess `max(0, sim_T(i, i±1) - sim_S(i, i±1))` (v2.0+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_bleed_scores: Option<Vec<f64>>,
    /// Local sliding-window (±2) relational matrix divergence `mean |sim_T(i,j) - sim_S(i,j)|` (v2.0+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_matrix_divergence: Option<Vec<f64>>,
    /// Sliding-window (±5) local-vs-global in-language Zipfian burstiness divergence (v2.0+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub burstiness_divergence: Option<Vec<f64>>,
    /// Verse indices where isolated `W=1` looks anomalous yet `W=3` snaps back to normal (likely harmless boundary shift).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_shift_indices: Option<Vec<usize>>,
    /// Calibrated Heaps' law vocabulary-growth slope discrepancy `|z_res(beta_S, beta_T)|` (v2.3.0+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heaps_beta_delta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heaps_beta_source: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heaps_beta_target: Option<f64>,
    /// Calibrated lag-1..3 adjacent char-3gram autocorrelation curve discrepancy (v2.3.0+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lag_autocorr_delta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lag_autocorr_source: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lag_autocorr_target: Option<[f64; 3]>,
    /// Centered 5-verse rolling dual-side total-surprisal drift `|mean(z_info)|` per verse (v2.3.0+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rolling_info_drift: Option<Vec<f64>>,
    /// Centered 5-verse rolling dual-side per-token entropy drift `|mean(z_ent)|` per verse (v2.3.0+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rolling_entropy_drift: Option<Vec<f64>>,
    /// Combined calibrated dual-side macro passage drift anomaly score (higher = stronger structural/flattening drift, v2.3.0+).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub macro_drift_score: Option<f64>,
}

pub fn scan_passage_drift(
    scorer: &FastIsoV12,
    sources: &[&str],
    targets: &[&str],
) -> PassageDriftReport {
    let n = sources.len().min(targets.len());
    if n == 0 {
        return PassageDriftReport {
            engine_version: scorer.engine_version.clone(),
            mean_verse_iso: 0.0,
            mean_win3_iso: 0.0,
            transition_iso: 0.0,
            term_consistency_rate: 1.0,
            term_splits: Vec::new(),
            flagged_verses: Vec::new(),
            verse_iso_scores: Vec::new(),
            worst_seams: Vec::new(),
            shunted_verse_scores: None,
            context_bleed_scores: None,
            local_matrix_divergence: None,
            burstiness_divergence: None,
            boundary_shift_indices: None,
            heaps_beta_delta: None,
            heaps_beta_source: None,
            heaps_beta_target: None,
            lag_autocorr_delta: None,
            lag_autocorr_source: None,
            lag_autocorr_target: None,
            rolling_info_drift: None,
            rolling_entropy_drift: None,
            macro_drift_score: None,
        };
    }

    let v_totals: Vec<f64> = (0..n)
        .map(|i| scorer.score_batch(sources[i], &[targets[i]])[0].total)
        .collect();

    let n_win = n.saturating_sub(2).max(1);
    let mut win_scores = Vec::with_capacity(n_win);
    for i in 0..n_win {
        let end = (i + 3).min(n);
        let ws = sources[i..end].join(" ");
        let wt = targets[i..end].join(" ");
        win_scores.push(scorer.score_batch(&ws, &[wt.as_str()])[0].total);
    }

    // Adjacent-verse transition isomorphism
    let vs_rows: Vec<_> = sources[..n].iter().map(|&s| scorer.vec_s.transform_one(s)).collect();
    let vt_rows: Vec<_> = targets[..n].iter().map(|&t| scorer.vec_t.transform_one(t)).collect();
    let mut adj_s = Vec::with_capacity(n.saturating_sub(1));
    let mut adj_t = Vec::with_capacity(n.saturating_sub(1));
    for i in 0..n.saturating_sub(1) {
        adj_s.push(TfidfMatrix::dot_sparse(&vs_rows[i], &vs_rows[i + 1]));
        adj_t.push(TfidfMatrix::dot_sparse(&vt_rows[i], &vt_rows[i + 1]));
    }

    let (trans_iso, seam_gaps) = if adj_s.len() >= 3 {
        let ms = adj_s.iter().sum::<f64>() / adj_s.len() as f64;
        let mt = adj_t.iter().sum::<f64>() / adj_t.len() as f64;
        let ss = (adj_s.iter().map(|&x| (x - ms) * (x - ms)).sum::<f64>() / adj_s.len() as f64).sqrt();
        let st = (adj_t.iter().map(|&x| (x - mt) * (x - mt)).sum::<f64>() / adj_t.len() as f64).sqrt();
        let ti = if ss > 1e-8 && st > 1e-8 {
            let cov = adj_s
                .iter()
                .zip(adj_t.iter())
                .map(|(&a, &b)| (a - ms) * (b - mt))
                .sum::<f64>()
                / adj_s.len() as f64;
            cov / (ss * st)
        } else {
            0.0
        };
        let gaps: Vec<f64> = adj_s
            .iter()
            .zip(adj_t.iter())
            .map(|(&a, &b)| ((a - ms) / (ss + 1e-6) - (b - mt) / (st + 1e-6)).abs())
            .collect();
        (ti, gaps)
    } else {
        (0.0, vec![0.0; adj_s.len()])
    };

    // Intra-passage terminology consistency audit
    let mut src_occ: AHashMap<String, Vec<usize>> = AHashMap::new();
    let tgt_tok_sets: Vec<AHashSet<String>> = targets[..n]
        .iter()
        .map(|&t| tokenize(t).into_iter().collect())
        .collect();
    for (idx, &s) in sources[..n].iter().enumerate() {
        let uniq: AHashSet<String> = tokenize(s).into_iter().collect();
        for w in uniq {
            if w.chars().count() >= 4 && !is_stop_en(&w) {
                src_occ.entry(w).or_default().push(idx);
            }
        }
    }

    let mut term_splits = Vec::new();
    let mut consistent_hits = 0usize;
    let mut total_repeated = 0usize;

    if let Some(ref ibm) = scorer.ibm1 {
        for (sw, v_idxs) in src_occ {
            if v_idxs.len() < 2 || ibm.src_df.get(sw.as_str()).copied().unwrap_or(0) < 3 {
                continue;
            }
            let cand_t: Vec<String> = ibm
                .t_given_s
                .top_targets(&sw)
                .into_iter()
                .take(6)
                .filter(|&(t, p)| t != "<NULL>" && p >= 0.08)
                .map(|(t, _)| t.to_string())
                .collect();
            if cand_t.is_empty() {
                continue;
            }
            total_repeated += 1;
            let mut chosen_per_v: AHashMap<usize, String> = AHashMap::new();
            for &vi in &v_idxs {
                if let Some(found) = cand_t.iter().find(|t| tgt_tok_sets[vi].contains(t.as_str())) {
                    chosen_per_v.insert(vi, found.clone());
                }
            }
            let mut uniq_forms: AHashMap<String, usize> = AHashMap::new();
            for v in chosen_per_v.values() {
                *uniq_forms.entry(v.clone()).or_insert(0) += 1;
            }
            let missing_vs: Vec<usize> = v_idxs
                .iter()
                .copied()
                .filter(|vi| !chosen_per_v.contains_key(vi))
                .collect();
            if uniq_forms.len() == 1 && missing_vs.is_empty() {
                consistent_hits += 1;
            } else if uniq_forms.len() >= 2 || (uniq_forms.len() == 1 && !missing_vs.is_empty()) {
                let dominant = uniq_forms
                    .iter()
                    .max_by_key(|(_, &c)| c)
                    .map(|(k, _)| k.clone())
                    .unwrap_or_else(|| cand_t[0].clone());
                term_splits.push(TermSplit {
                    source_word: sw,
                    dominant_target: dominant,
                    form_counts: uniq_forms,
                    verse_indices: v_idxs,
                    missing_indices: missing_vs,
                });
            }
        }
    }

    let term_consistency_rate = consistent_hits as f64 / total_repeated.max(1) as f64;

    let v_mu = v_totals.iter().sum::<f64>() / n as f64;
    let v_sd = (v_totals.iter().map(|&x| (x - v_mu) * (x - v_mu)).sum::<f64>() / n as f64).sqrt() + 1e-6;
    let mut v_anom: Vec<f64> = v_totals.iter().map(|&x| -((x - v_mu) / v_sd)).collect();
    for (i, &g) in seam_gaps.iter().enumerate() {
        if g > 1.3 {
            v_anom[i] += 0.35 * g;
            v_anom[i + 1] += 0.35 * g;
        }
    }
    for ts in &term_splits {
        for &vi in &ts.missing_indices {
            v_anom[vi] += 0.5;
        }
        for &vi in &ts.verse_indices {
            if !tgt_tok_sets[vi].contains(ts.dominant_target.as_str()) {
                v_anom[vi] += 0.35;
            }
        }
    }

    let mut flagged: Vec<usize> = (0..n).collect();
    flagged.sort_by(|&a, &b| v_anom[b].partial_cmp(&v_anom[a]).unwrap_or(std::cmp::Ordering::Equal));
    flagged.truncate(6);

    let mut worst_seams: Vec<SeamGap> = seam_gaps
        .iter()
        .enumerate()
        .map(|(i, &gap)| SeamGap {
            left_index: i,
            right_index: i + 1,
            gap,
        })
        .collect();
    worst_seams.sort_by(|a, b| b.gap.partial_cmp(&a.gap).unwrap_or(std::cmp::Ordering::Equal));
    worst_seams.truncate(3);

    term_splits.truncate(8);

    PassageDriftReport {
        engine_version: scorer.engine_version.clone(),
        mean_verse_iso: v_mu,
        mean_win3_iso: win_scores.iter().sum::<f64>() / win_scores.len() as f64,
        transition_iso: trans_iso,
        term_consistency_rate,
        term_splits,
        flagged_verses: flagged,
        verse_iso_scores: v_totals,
        worst_seams,
        shunted_verse_scores: None,
        context_bleed_scores: None,
        local_matrix_divergence: None,
        burstiness_divergence: None,
        boundary_shift_indices: None,
        heaps_beta_delta: None,
        heaps_beta_source: None,
        heaps_beta_target: None,
        lag_autocorr_delta: None,
        lag_autocorr_source: None,
        lag_autocorr_target: None,
        rolling_info_drift: None,
        rolling_entropy_drift: None,
        macro_drift_score: None,
    }
}

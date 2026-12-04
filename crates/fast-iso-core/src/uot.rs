use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};

use crate::text::word_morph_views_universal;

/// Compact directional FastAlign table (diagonal positional prior + Dirichlet smoothing).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastAlignDir {
    pub src_vocab: AHashMap<String, u32>,
    pub tgt_vocab: AHashMap<String, u32>,
    /// For each src_id: sorted `(tgt_id, prob)` pairs.
    pub rows: Vec<Vec<(u32, f32)>>,
    pub best_conf: Vec<f32>,
}

impl FastAlignDir {
    pub fn fit(
        src_docs: &[Vec<String>],
        tgt_docs: &[Vec<String>],
        n_iter: usize,
        dirichlet_alpha: f64,
        min_prob: f64,
    ) -> Self {
        let n_docs = src_docs.len().min(tgt_docs.len());
        let mut src_vocab: AHashMap<String, u32> = AHashMap::new();
        let mut tgt_vocab: AHashMap<String, u32> = AHashMap::new();

        // Encode docs to compact u32 IDs (capped at 48 tokens/doc via even stride for O(N) fit speed on long paraphrases)
        let mut s_ids_docs: Vec<Vec<u32>> = Vec::with_capacity(n_docs);
        let mut t_ids_docs: Vec<Vec<u32>> = Vec::with_capacity(n_docs);

        for d in 0..n_docs {
            let sw = &src_docs[d];
            let tw = &tgt_docs[d];
            if sw.is_empty() || tw.is_empty() {
                continue;
            }
            let m = sw.len().min(48);
            let n = tw.len().min(48);
            let s_step = if sw.len() > m { sw.len() as f64 / m as f64 } else { 1.0 };
            let t_step = if tw.len() > n { tw.len() as f64 / n as f64 } else { 1.0 };
            let mut s_row = Vec::with_capacity(m);
            for i in 0..m {
                let w = &sw[(i as f64 * s_step) as usize];
                let next = src_vocab.len() as u32;
                let id = *src_vocab.entry(w.clone()).or_insert(next);
                s_row.push(id);
            }
            let mut t_row = Vec::with_capacity(n);
            for j in 0..n {
                let w = &tw[(j as f64 * t_step) as usize];
                let next = tgt_vocab.len() as u32;
                let id = *tgt_vocab.entry(w.clone()).or_insert(next);
                t_row.push(id);
            }
            s_ids_docs.push(s_row);
            t_ids_docs.push(t_row);
        }

        let n_s = src_vocab.len();
        let n_t = tgt_vocab.len();
        if s_ids_docs.is_empty() || n_s == 0 || n_t == 0 {
            return Self {
                src_vocab,
                tgt_vocab,
                rows: vec![Vec::new(); n_s],
                best_conf: vec![0.0; n_s],
            };
        }

        let stride = (n_t as u64) + 1;
        // Build flat deduplicated edge list once so EM iterations run with ZERO hash lookups!
        let mut key_to_uid: AHashMap<u64, u32> = AHashMap::with_capacity(n_s * 8);
        let mut us: Vec<u32> = Vec::with_capacity(n_s * 8);
        let mut ut: Vec<u32> = Vec::with_capacity(n_s * 8);
        let mut edge_to_uid: Vec<u32> = Vec::new();
        let mut edge_diag: Vec<f32> = Vec::new();
        let mut group_ids: Vec<u32> = Vec::new();
        let mut init_cnt: Vec<f64> = Vec::with_capacity(n_s * 8);
        let mut gid: u32 = 0;

        for (s_row, t_row) in s_ids_docs.iter().zip(t_ids_docs.iter()) {
            let m = s_row.len();
            let n = t_row.len();
            let inv_m = 1.0 / m as f64;
            let inv_n = 1.0 / n as f64;
            for (j, &tid) in t_row.iter().enumerate() {
                let pj = (j as f64 + 0.5) * inv_n;
                for (i, &sid) in s_row.iter().enumerate() {
                    let pi = (i as f64 + 0.5) * inv_m;
                    let dist = (pi - pj).abs();
                    let w0 = (-3.0 * dist).exp();
                    let key = (sid as u64) * stride + (tid as u64);
                    let uid = if let Some(&u) = key_to_uid.get(&key) {
                        u
                    } else {
                        let u = us.len() as u32;
                        key_to_uid.insert(key, u);
                        us.push(sid);
                        ut.push(tid);
                        init_cnt.push(0.0);
                        u
                    };
                    init_cnt[uid as usize] += w0;
                    if n_iter > 0 {
                        edge_to_uid.push(uid);
                        edge_diag.push((-3.5 * dist).exp() as f32);
                        group_ids.push(gid);
                    }
                }
                gid += 1;
            }
        }
        drop(key_to_uid);

        let n_uniq = us.len();
        let mut s_tot = vec![0.0f64; n_s];
        for u in 0..n_uniq {
            s_tot[us[u] as usize] += init_cnt[u];
        }
        let mut probs = vec![0.0f64; n_uniq];
        for u in 0..n_uniq {
            probs[u] = init_cnt[u] / (s_tot[us[u] as usize] + 0.8);
        }

        // FastAlign Dirichlet EM iterations on contiguous flat arrays
        if n_iter > 0 {
            let mut z = vec![0.0f64; gid as usize];
            let mut u_cnt = vec![0.0f64; n_uniq];
            let n_edges = edge_to_uid.len();
            for _ in 0..n_iter {
                z.fill(0.05); // NULL sink
                for e in 0..n_edges {
                    let u = edge_to_uid[e] as usize;
                    let p = probs[u].max(1e-4) * edge_diag[e] as f64;
                    z[group_ids[e] as usize] += p;
                }
                u_cnt.fill(0.0);
                for e in 0..n_edges {
                    let u = edge_to_uid[e] as usize;
                    let p = probs[u].max(1e-4) * edge_diag[e] as f64;
                    u_cnt[u] += p / z[group_ids[e] as usize];
                }
                s_tot.fill(0.0);
                for u in 0..n_uniq {
                    s_tot[us[u] as usize] += u_cnt[u];
                }
                for u in 0..n_uniq {
                    let p = u_cnt[u] / (s_tot[us[u] as usize] + dirichlet_alpha);
                    probs[u] = if p >= min_prob { p } else { 0.0 };
                }
            }
        }

        let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_s];
        let mut best_conf = vec![0.0f32; n_s];
        for u in 0..n_uniq {
            let p = probs[u];
            if p < min_prob {
                continue;
            }
            let sid = us[u] as usize;
            let tid = ut[u];
            let pf = p as f32;
            rows[sid].push((tid, pf));
            if pf > best_conf[sid] {
                best_conf[sid] = pf;
            }
        }
        for row in &mut rows {
            if row.len() > 12 {
                row.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                row.truncate(12);
            }
            row.sort_unstable_by_key(|&(tid, _)| tid);
        }

        Self {
            src_vocab,
            tgt_vocab,
            rows,
            best_conf,
        }
    }

    #[inline]
    pub fn prob(&self, s: &str, t: &str) -> f64 {
        let Some(&sid) = self.src_vocab.get(s) else {
            return 0.0;
        };
        let Some(&tid) = self.tgt_vocab.get(t) else {
            return 0.0;
        };
        self.prob_by_id(sid, tid)
    }

    #[inline]
    pub fn prob_by_id(&self, sid: u32, tid: u32) -> f64 {
        let row = &self.rows[sid as usize];
        match row.binary_search_by_key(&tid, |&(k, _)| k) {
            Ok(idx) => row[idx].1 as f64,
            Err(_) => 0.0,
        }
    }

    #[inline]
    pub fn best_conf_for(&self, s: &str) -> f64 {
        self.src_vocab
            .get(s)
            .map(|&sid| self.best_conf[sid as usize] as f64)
            .unwrap_or(0.0)
    }
}

/// Output of Unbalanced Sinkhorn Optimal Transport alignment on one `(source, candidate)` pair.
#[derive(Debug, Clone, Default)]
pub struct UotScore {
    pub src_null_max: f64,
    pub src_null_mean: f64,
    pub tgt_null_max: f64,
    pub tgt_null_mean: f64,
    pub transport_cost: f64,
    pub diag_viol: f64,
    pub mass_score: f64,
    pub order_score: f64,
    pub worst_src_idx: Option<usize>,
    pub worst_tgt_idx: Option<usize>,
    pub src_nulls: Vec<f32>,
    pub tgt_nulls: Vec<f32>,
}

/// Bidirectional Bayesian Dirichlet FastAlign + Entropic Unbalanced Sinkhorn OT (`FastAlignUot`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastAlignUot {
    pub n_docs: usize,
    pub s_df: AHashMap<String, u32>,
    pub t_df: AHashMap<String, u32>,
    pub t_given_s: FastAlignDir,
    pub s_given_t: FastAlignDir,
    pub stem_t_given_s: FastAlignDir,
    #[serde(default)]
    pub stem_s_given_t: Option<FastAlignDir>,
}

impl FastAlignUot {
    pub fn fit(src_toks: &[Vec<String>], tgt_toks: &[Vec<String>], max_pairs: usize) -> Self {
        let total = src_toks.len().min(tgt_toks.len());
        let cap = if max_pairs > 0 && total > max_pairs { max_pairs } else { total };
        let step = if cap > 0 { total as f64 / cap as f64 } else { 1.0 };

        let mut s_docs: Vec<Vec<String>> = Vec::with_capacity(cap);
        let mut t_docs: Vec<Vec<String>> = Vec::with_capacity(cap);
        let mut s_sub_raw: Vec<Vec<String>> = Vec::with_capacity(cap);
        let mut t_sub_raw: Vec<Vec<String>> = Vec::with_capacity(cap);
        let mut s_df: AHashMap<String, u32> = AHashMap::new();
        let mut t_df: AHashMap<String, u32> = AHashMap::new();
        let mut s_sub_df: AHashMap<String, u32> = AHashMap::new();
        let mut t_sub_df: AHashMap<String, u32> = AHashMap::new();

        for i in 0..cap {
            let idx = (i as f64 * step) as usize;
            let sw = &src_toks[idx];
            let tw = &tgt_toks[idx];
            if sw.is_empty() || tw.is_empty() {
                continue;
            }
            let s_set: AHashSet<&str> = sw.iter().map(|s| s.as_str()).collect();
            for s in s_set {
                *s_df.entry(s.to_string()).or_insert(0) += 1;
            }
            let t_set: AHashSet<&str> = tw.iter().map(|s| s.as_str()).collect();
            for t in t_set {
                *t_df.entry(t.to_string()).or_insert(0) += 1;
            }

            let mut ss = Vec::with_capacity(sw.len() * 3);
            let mut ss_seen = AHashSet::with_capacity(sw.len() * 3);
            for w in sw {
                for v in word_morph_views_universal(w) {
                    if ss_seen.insert(v.clone()) {
                        *s_sub_df.entry(v.clone()).or_insert(0) += 1;
                        ss.push(v);
                    }
                }
            }
            let mut ts = Vec::with_capacity(tw.len() * 3);
            let mut ts_seen = AHashSet::with_capacity(tw.len() * 3);
            for w in tw {
                for v in word_morph_views_universal(w) {
                    if ts_seen.insert(v.clone()) {
                        *t_sub_df.entry(v.clone()).or_insert(0) += 1;
                        ts.push(v);
                    }
                }
            }
            s_sub_raw.push(ss);
            t_sub_raw.push(ts);
            s_docs.push(sw.clone());
            t_docs.push(tw.clone());
        }

        let n_docs = s_docs.len().max(1);
        let max_affix_df = ((0.35 * n_docs as f64) as u32).max(12);
        let s_stem_docs: Vec<Vec<String>> = s_sub_raw
            .into_iter()
            .map(|doc| {
                doc.into_iter()
                    .filter(|v| {
                        let df = s_sub_df.get(v.as_str()).copied().unwrap_or(0);
                        df >= 2 && df <= max_affix_df
                    })
                    .collect()
            })
            .collect();
        let t_stem_docs: Vec<Vec<String>> = t_sub_raw
            .into_iter()
            .map(|doc| {
                doc.into_iter()
                    .filter(|v| {
                        let df = t_sub_df.get(v.as_str()).copied().unwrap_or(0);
                        df >= 2 && df <= max_affix_df
                    })
                    .collect()
            })
            .collect();

        let t_given_s = FastAlignDir::fit(&s_docs, &t_docs, 2, 0.4, 2e-3);
        let s_given_t = FastAlignDir::fit(&t_docs, &s_docs, 2, 0.4, 2e-3);
        // Bidirectional universal subword/stem fallback (handles fusional, Semitic, Bantu, agglutinative, circumfix)
        let stem_t_given_s = FastAlignDir::fit(&s_stem_docs, &t_stem_docs, 1, 1.0, 2.0e-2);
        let stem_s_given_t = Some(FastAlignDir::fit(&t_stem_docs, &s_stem_docs, 1, 1.0, 2.0e-2));

        Self {
            n_docs,
            s_df,
            t_df,
            t_given_s,
            s_given_t,
            stem_t_given_s,
            stem_s_given_t,
        }
    }

    /// Best universal morphological alignment support for a target word `tw` against source words `sw`.
    pub fn max_morph_support_for_target(&self, tw: &str, sw: &[String]) -> f64 {
        let mut best = 0.0f64;
        for s in sw {
            let p1 = self.s_given_t.prob(tw, s);
            if p1 > best {
                best = p1;
            }
            let p2 = self.t_given_s.prob(s, tw);
            if p2 > best {
                best = p2;
            }
        }
        let t_views = word_morph_views_universal(tw);
        if t_views.is_empty() {
            return best;
        }
        let rev_tab = self.stem_s_given_t.as_ref();
        for s in sw {
            let s_views = word_morph_views_universal(s);
            for sv in &s_views {
                for tv in &t_views {
                    let pf = self.stem_t_given_s.prob(sv, tv);
                    if pf > best {
                        best = pf;
                    }
                    if let Some(rt) = rev_tab {
                        let pr = rt.prob(tv, sv);
                        if pr > best {
                            best = pr;
                        }
                    }
                }
            }
        }
        best
    }

    /// Run 10-iteration Entropic Unbalanced Sinkhorn OT (`eps=0.6`, `tau=1.8`, diagonal prior `2.6`).
    pub fn score_pair(&self, sw: &[String], tw: &[String]) -> UotScore {
        let m = sw.len().min(60);
        let n = tw.len().min(60);
        if m == 0 || n == 0 {
            return UotScore {
                src_null_max: 1.0,
                src_null_mean: 1.0,
                tgt_null_max: 1.0,
                tgt_null_mean: 1.0,
                transport_cost: 9.0,
                diag_viol: 0.0,
                mass_score: -10.0,
                order_score: 0.0,
                ..Default::default()
            };
        }

        let s_idx: Vec<usize> = if sw.len() > m {
            let step = sw.len() as f64 / m as f64;
            (0..m).map(|i| (i as f64 * step) as usize).collect()
        } else {
            (0..m).collect()
        };
        let t_idx: Vec<usize> = if tw.len() > n {
            let step = tw.len() as f64 / n as f64;
            (0..n).map(|j| (j as f64 * step) as usize).collect()
        } else {
            (0..n).collect()
        };

        let log_n = (self.n_docs as f64 + 1.0).ln();
        let mut a = vec![0.0f64; m];
        let mut b = vec![0.0f64; n];
        let mut s_conf = vec![0.0f64; m];
        let mut t_conf = vec![0.0f64; n];
        let mut sa = 0.0f64;
        let mut sb = 0.0f64;

        for i in 0..m {
            let w = &sw[s_idx[i]];
            let df = self.s_df.get(w.as_str()).copied().unwrap_or(0);
            a[i] = (log_n - (df as f64 + 1.0).ln()).max(0.5);
            s_conf[i] = if df >= 3 { self.t_given_s.best_conf_for(w) } else { 0.0 };
            sa += a[i];
        }
        for j in 0..n {
            let w = &tw[t_idx[j]];
            let df = self.t_df.get(w.as_str()).copied().unwrap_or(0);
            b[j] = (log_n - (df as f64 + 1.0).ln()).max(0.5);
            t_conf[j] = if df >= 3 { self.s_given_t.best_conf_for(w) } else { 0.0 };
            sb += b[j];
        }

        let scale = sa.max(sb).max(1.0);
        for v in &mut a {
            *v /= scale;
        }
        for v in &mut b {
            *v /= scale;
        }

        // Pre-resolve integer IDs once per token so the O(m*n) cost matrix runs with ZERO hash lookups!
        let s_fwd_ids: Vec<Option<u32>> = s_idx.iter().map(|&idx| self.t_given_s.src_vocab.get(sw[idx].as_str()).copied()).collect();
        let t_fwd_ids: Vec<Option<u32>> = t_idx.iter().map(|&idx| self.t_given_s.tgt_vocab.get(tw[idx].as_str()).copied()).collect();
        let t_rev_ids: Vec<Option<u32>> = t_idx.iter().map(|&idx| self.s_given_t.src_vocab.get(tw[idx].as_str()).copied()).collect();
        let s_rev_ids: Vec<Option<u32>> = s_idx.iter().map(|&idx| self.s_given_t.tgt_vocab.get(sw[idx].as_str()).copied()).collect();

        let s_sub_fwd: Vec<Vec<u32>> = s_idx
            .iter()
            .map(|&idx| {
                word_morph_views_universal(&sw[idx])
                    .into_iter()
                    .filter_map(|v| self.stem_t_given_s.src_vocab.get(v.as_str()).copied())
                    .collect()
            })
            .collect();
        let t_sub_fwd: Vec<Vec<u32>> = t_idx
            .iter()
            .map(|&idx| {
                word_morph_views_universal(&tw[idx])
                    .into_iter()
                    .filter_map(|v| self.stem_t_given_s.tgt_vocab.get(v.as_str()).copied())
                    .collect()
            })
            .collect();
        let t_sub_rev: Vec<Vec<u32>> = if let Some(ref rt) = self.stem_s_given_t {
            t_idx
                .iter()
                .map(|&idx| {
                    word_morph_views_universal(&tw[idx])
                        .into_iter()
                        .filter_map(|v| rt.src_vocab.get(v.as_str()).copied())
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        let s_sub_rev: Vec<Vec<u32>> = if let Some(ref rt) = self.stem_s_given_t {
            s_idx
                .iter()
                .map(|&idx| {
                    word_morph_views_universal(&sw[idx])
                        .into_iter()
                        .filter_map(|v| rt.tgt_vocab.get(v.as_str()).copied())
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };

        let eps = 0.6f64;
        let tau = 1.8f64;
        let fi = tau / (tau + eps); // 0.75
        let inv_eps = 1.0 / eps;
        let inv_m = 1.0 / m as f64;
        let inv_n = 1.0 / n as f64;

        let mut c_mat = vec![0.0f64; m * n];
        let mut k_mat = vec![0.0f64; m * n];

        for i in 0..m {
            let swi = &sw[s_idx[i]];
            let pi = (i as f64 + 0.5) * inv_m;
            let row = i * n;
            let sf_id = s_fwd_ids[i];
            let sr_id = s_rev_ids[i];
            let ssf = &s_sub_fwd[i];
            for j in 0..n {
                let twj = &tw[t_idx[j]];
                let pj = (j as f64 + 0.5) * inv_n;
                let mut p1 = match (sf_id, t_fwd_ids[j]) {
                    (Some(si), Some(ti)) => self.t_given_s.prob_by_id(si, ti),
                    _ => 0.0,
                };
                let mut p2 = match (t_rev_ids[j], sr_id) {
                    (Some(ti), Some(si)) => self.s_given_t.prob_by_id(ti, si),
                    _ => 0.0,
                };
                if p1 == 0.0 && p2 == 0.0 {
                    if swi == twj && swi.chars().count() >= 3 {
                        // Guard against same-script untranslated source copies (e.g. English word leaked into German):
                        // only grant cognate fallback if genuinely OOV in source OR attested in target corpus!
                        let sdf = self.s_df.get(swi.as_str()).copied().unwrap_or(0);
                        let tdf = self.t_df.get(twj.as_str()).copied().unwrap_or(0);
                        if sdf < 3 || tdf >= 2 {
                            p1 = 0.5;
                            p2 = 0.5;
                        }
                    } else {
                        let mut sp1 = 0.0f64;
                        let mut sp2 = 0.0f64;
                        if !ssf.is_empty() && !t_sub_fwd[j].is_empty() {
                            for &sv in ssf {
                                for &tv in &t_sub_fwd[j] {
                                    let pf = self.stem_t_given_s.prob_by_id(sv, tv);
                                    if pf > sp1 {
                                        sp1 = pf;
                                    }
                                }
                            }
                        }
                        if let Some(ref rt) = self.stem_s_given_t {
                            if !t_sub_rev[j].is_empty() && !s_sub_rev[i].is_empty() {
                                for &tv in &t_sub_rev[j] {
                                    for &sv in &s_sub_rev[i] {
                                        let pr = rt.prob_by_id(tv, sv);
                                        if pr > sp2 {
                                            sp2 = pr;
                                        }
                                    }
                                }
                            }
                        }
                        if sp1 > 0.0 || sp2 > 0.0 {
                            let sp = sp1.max(sp2);
                            p1 = if sp1 > 0.0 { sp1 * 0.72 } else { sp * 0.65 };
                            p2 = if sp2 > 0.0 { sp2 * 0.72 } else { sp * 0.65 };
                        }
                    }
                }
                let lex_cost = -0.5 * (p1.max(1e-4).ln() + p2.max(1e-4).ln());
                let pos_cost = 2.6 * (pi - pj).abs();
                let c = lex_cost + pos_cost;
                c_mat[row + j] = c;
                k_mat[row + j] = (-c * inv_eps).exp();
            }
        }

        // 10 Unbalanced Sinkhorn-Knopp iterations
        let mut u = vec![1.0f64; m];
        let mut v = vec![1.0f64; n];
        for _ in 0..10 {
            for i in 0..m {
                let row = i * n;
                let mut s = 0.0f64;
                for j in 0..n {
                    s += k_mat[row + j] * v[j];
                }
                u[i] = (a[i] / s.max(1e-30)).powf(fi);
            }
            for j in 0..n {
                let mut s = 0.0f64;
                for i in 0..m {
                    s += k_mat[i * n + j] * u[i];
                }
                v[j] = (b[j] / s.max(1e-30)).powf(fi);
            }
        }

        let mut src_null_max = 0.0f64;
        let mut src_null_sum = 0.0f64;
        let mut tgt_null_max = 0.0f64;
        let mut tgt_null_sum = 0.0f64;
        let mut sum_a = 0.0f64;
        let mut sum_b = 0.0f64;
        let mut tot_mass = 0.0f64;
        let mut tot_cost = 0.0f64;
        let mut tot_pos = 0.0f64;
        let mut worst_src_idx: Option<usize> = None;
        let mut worst_tgt_idx: Option<usize> = None;
        let mut src_nulls = vec![0.0f32; sw.len()];
        let mut tgt_nulls = vec![0.0f32; tw.len()];

        for i in 0..m {
            let row = i * n;
            let pi = (i as f64 + 0.5) * inv_m;
            let mut row_m = 0.0f64;
            for j in 0..n {
                let pij = u[i] * k_mat[row + j] * v[j];
                row_m += pij;
                tot_mass += pij;
                tot_cost += pij * c_mat[row + j];
                tot_pos += pij * (pi - (j as f64 + 0.5) * inv_n).abs();
            }
            let nf = (1.0 - row_m / a[i].max(1e-9)).max(0.0) * s_conf[i];
            src_nulls[s_idx[i]] = nf as f32;
            if nf > src_null_max {
                src_null_max = nf;
                worst_src_idx = Some(s_idx[i]);
            }
            src_null_sum += nf * a[i];
            sum_a += a[i];
        }

        for j in 0..n {
            let mut col_m = 0.0f64;
            for i in 0..m {
                col_m += u[i] * k_mat[i * n + j] * v[j];
            }
            let nf = (1.0 - col_m / b[j].max(1e-9)).max(0.0) * t_conf[j];
            tgt_nulls[t_idx[j]] = nf as f32;
            if nf > tgt_null_max {
                tgt_null_max = nf;
                worst_tgt_idx = Some(t_idx[j]);
            }
            tgt_null_sum += nf * b[j];
            sum_b += b[j];
        }

        let src_null_mean = src_null_sum / sum_a.max(1e-9);
        let tgt_null_mean = tgt_null_sum / sum_b.max(1e-9);
        let transport_cost = tot_cost / tot_mass.max(1e-9);
        let len_gate = ((m.min(n) as f64 - 3.0) / 4.0).clamp(0.0, 1.0);
        let diag_viol = len_gate * (tot_pos / tot_mass.max(1e-9));

        let mass_score = -(1.2 * src_null_max
            + 1.2 * tgt_null_max
            + 2.0 * (src_null_mean + tgt_null_mean)
            + 0.35 * transport_cost);
        let order_score = -diag_viol;

        UotScore {
            src_null_max,
            src_null_mean,
            tgt_null_max,
            tgt_null_mean,
            transport_cost,
            diag_viol,
            mass_score,
            order_score,
            worst_src_idx,
            worst_tgt_idx,
            src_nulls,
            tgt_nulls,
        }
    }
}

use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};

use crate::text::{morph_views, strip_marks, unique_ordered};

/// Compact sparse translation table using integer IDs (much smaller & faster than nested string maps).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseAlignTable {
    pub s_vocab: AHashMap<String, u32>,
    pub t_vocab: AHashMap<String, u32>,
    pub t_words: Vec<String>,
    /// For each s_id: sorted vec of `(t_id, prob)`
    pub rows: Vec<Vec<(u32, f32)>>,
    pub best_conf: Vec<f32>,
}

impl SparseAlignTable {
    pub fn fit(pairs: &[(Vec<String>, Vec<String>)], n_iter: usize, min_prob: f64) -> Self {
        let mut s_vocab: AHashMap<String, u32> = AHashMap::new();
        let mut t_vocab: AHashMap<String, u32> = AHashMap::new();
        let mut t_words: Vec<String> = Vec::new();
        s_vocab.insert("<NULL>".to_string(), 0);

        let mut edges_s: Vec<u32> = Vec::new();
        let mut edges_t: Vec<u32> = Vec::new();
        let mut group_ids: Vec<u32> = Vec::new();
        let mut gid: u32 = 0;

        for (st, tt) in pairs {
            if st.is_empty() || tt.is_empty() {
                continue;
            }
            let s_uniq = unique_ordered(st);
            let t_uniq = unique_ordered(tt);
            let mut s_ids: Vec<u32> = Vec::with_capacity(s_uniq.len() + 1);
            s_ids.push(0);
            for w in s_uniq {
                let next_id = s_vocab.len() as u32;
                let id = *s_vocab.entry(w).or_insert(next_id);
                s_ids.push(id);
            }
            let mut t_ids: Vec<u32> = Vec::with_capacity(t_uniq.len());
            for w in t_uniq {
                let id = if let Some(&existing) = t_vocab.get(&w) {
                    existing
                } else {
                    let next_id = t_words.len() as u32;
                    t_vocab.insert(w.clone(), next_id);
                    t_words.push(w);
                    next_id
                };
                t_ids.push(id);
            }
            for &tid in &t_ids {
                for &sid in &s_ids {
                    edges_s.push(sid);
                    edges_t.push(tid);
                    group_ids.push(gid);
                }
                gid += 1;
            }
        }

        let n_s = s_vocab.len();
        let n_t = t_words.len();
        if edges_s.is_empty() {
            return Self {
                s_vocab,
                t_vocab,
                t_words,
                rows: vec![Vec::new(); n_s],
                best_conf: vec![0.0; n_s],
            };
        }

        // Deduplicate (s, t) edges via 64-bit key
        let stride = (n_t as u64) + 1;
        let mut edge_to_uid: Vec<u32> = Vec::with_capacity(edges_s.len());
        let mut key_to_uid: AHashMap<u64, u32> = AHashMap::with_capacity(edges_s.len() / 2);
        let mut us: Vec<u32> = Vec::new();
        let mut ut: Vec<u32> = Vec::new();

        for i in 0..edges_s.len() {
            let sid = edges_s[i];
            let tid = edges_t[i];
            let key = (sid as u64) * stride + (tid as u64);
            let uid = if let Some(&u) = key_to_uid.get(&key) {
                u
            } else {
                let u = us.len() as u32;
                key_to_uid.insert(key, u);
                us.push(sid);
                ut.push(tid);
                u
            };
            edge_to_uid.push(uid);
        }

        let n_uniq = us.len();
        let mut u_cnt = vec![0.0f64; n_uniq];
        for &u in &edge_to_uid {
            u_cnt[u as usize] += 1.0;
        }
        let mut s_tot = vec![0.0f64; n_s];
        for u in 0..n_uniq {
            s_tot[us[u] as usize] += u_cnt[u];
        }
        let mut probs = vec![0.0f64; n_uniq];
        for u in 0..n_uniq {
            let d = s_tot[us[u] as usize].max(1e-12);
            probs[u] = u_cnt[u] / d;
        }

        let mut z = vec![0.0f64; gid as usize];
        for _ in 0..n_iter {
            z.fill(0.0);
            for i in 0..edge_to_uid.len() {
                z[group_ids[i] as usize] += probs[edge_to_uid[i] as usize];
            }
            u_cnt.fill(0.0);
            for i in 0..edge_to_uid.len() {
                let u = edge_to_uid[i] as usize;
                let denom = z[group_ids[i] as usize].max(1e-12);
                u_cnt[u] += probs[u] / denom;
            }
            s_tot.fill(0.0);
            for u in 0..n_uniq {
                s_tot[us[u] as usize] += u_cnt[u];
            }
            for u in 0..n_uniq {
                let d = s_tot[us[u] as usize].max(1e-12);
                probs[u] = u_cnt[u] / d;
            }
        }

        let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_s];
        let mut best_conf = vec![0.0f32; n_s];
        for u in 0..n_uniq {
            if probs[u] >= min_prob {
                let si = us[u] as usize;
                let ti = ut[u];
                let pr = probs[u] as f32;
                rows[si].push((ti, pr));
                if si != 0 && pr > best_conf[si] {
                    best_conf[si] = pr;
                }
            }
        }
        for row in &mut rows {
            row.sort_unstable_by_key(|&(ti, _)| ti);
        }

        Self {
            s_vocab,
            t_vocab,
            t_words,
            rows,
            best_conf,
        }
    }

    #[inline]
    pub fn get_row(&self, s: &str) -> Option<(usize, &[(u32, f32)])> {
        let &sid = self.s_vocab.get(s)?;
        let row = &self.rows[sid as usize];
        if row.is_empty() {
            None
        } else {
            Some((sid as usize, row.as_slice()))
        }
    }

    #[inline]
    pub fn lookup_in_row(&self, row: &[(u32, f32)], t: &str) -> f64 {
        let Some(&tid) = self.t_vocab.get(t) else {
            return 0.0;
        };
        match row.binary_search_by_key(&tid, |&(k, _)| k) {
            Ok(idx) => row[idx].1 as f64,
            Err(_) => 0.0,
        }
    }

    #[inline]
    pub fn prob(&self, s: &str, t: &str) -> f64 {
        match self.get_row(s) {
            Some((_, row)) => self.lookup_in_row(row, t),
            None => 0.0,
        }
    }

    #[inline]
    pub fn best_conf_for(&self, s: &str) -> f64 {
        self.s_vocab
            .get(s)
            .map(|&sid| self.best_conf[sid as usize] as f64)
            .unwrap_or(0.0)
    }

    /// Return `(target_word, prob)` pairs for `s`, sorted descending by `prob`.
    pub fn top_targets(&self, s: &str) -> Vec<(&str, f64)> {
        let Some((_, row)) = self.get_row(s) else {
            return Vec::new();
        };
        let mut out: Vec<(&str, f64)> = row
            .iter()
            .map(|&(tid, pr)| (self.t_words[tid as usize].as_str(), pr as f64))
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }
}

/// Full-corpus bidirectional word + subword/consonantal-skeleton IBM Model 1 (`FastSubwordIBM1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastSubwordIBM1 {
    pub n_docs: usize,
    pub src_df: AHashMap<String, u32>,
    pub tgt_df: AHashMap<String, u32>,
    pub src_idf: AHashMap<String, f32>,
    pub tgt_idf: AHashMap<String, f32>,
    pub src_aug_df: AHashMap<String, u32>,
    pub tgt_aug_df: AHashMap<String, u32>,
    pub t_given_s: SparseAlignTable,
    pub s_given_t: SparseAlignTable,
    pub st_given_s: SparseAlignTable,
    pub ss_given_t: SparseAlignTable,
}

impl FastSubwordIBM1 {
    pub fn fit(
        src_toks: &[Vec<String>],
        tgt_toks: &[Vec<String>],
        n_iter: usize,
        max_pairs: usize,
    ) -> Self {
        let total_pairs = src_toks.len().min(tgt_toks.len());
        let pairs: Vec<(Vec<String>, Vec<String>)> = if total_pairs > max_pairs && max_pairs > 0 {
            let step = total_pairs as f64 / max_pairs as f64;
            (0..max_pairs)
                .map(|i| {
                    let idx = (i as f64 * step) as usize;
                    (src_toks[idx].clone(), tgt_toks[idx].clone())
                })
                .collect()
        } else {
            (0..total_pairs)
                .map(|i| (src_toks[i].clone(), tgt_toks[i].clone()))
                .collect()
        };

        let n_docs = pairs.len().max(1);
        let mut src_df: AHashMap<String, u32> = AHashMap::new();
        let mut tgt_df: AHashMap<String, u32> = AHashMap::new();
        let mut src_aug_df: AHashMap<String, u32> = AHashMap::new();
        let mut tgt_aug_df: AHashMap<String, u32> = AHashMap::new();

        let mut src_aug_pairs: Vec<Vec<String>> = Vec::with_capacity(pairs.len());
        let mut tgt_aug_pairs: Vec<Vec<String>> = Vec::with_capacity(pairs.len());

        for (st, tt) in &pairs {
            let s_set: AHashSet<&str> = st.iter().map(|s| s.as_str()).collect();
            for s in s_set {
                *src_df.entry(s.to_string()).or_insert(0) += 1;
            }
            let t_set: AHashSet<&str> = tt.iter().map(|s| s.as_str()).collect();
            for t in t_set {
                *tgt_df.entry(t.to_string()).or_insert(0) += 1;
            }

            let sa = morph_views(st);
            let ta = morph_views(tt);
            let sa_set: AHashSet<&str> = sa.iter().map(|s| s.as_str()).collect();
            for s in sa_set {
                *src_aug_df.entry(s.to_string()).or_insert(0) += 1;
            }
            let ta_set: AHashSet<&str> = ta.iter().map(|s| s.as_str()).collect();
            for t in ta_set {
                *tgt_aug_df.entry(t.to_string()).or_insert(0) += 1;
            }
            src_aug_pairs.push(sa);
            tgt_aug_pairs.push(ta);
        }

        let nd_f = n_docs as f64;
        let src_idf: AHashMap<String, f32> = src_df
            .iter()
            .map(|(w, &df)| (w.clone(), (((nd_f + 1.0) / (df as f64 + 1.0)).ln() + 1.0) as f32))
            .collect();
        let tgt_idf: AHashMap<String, f32> = tgt_df
            .iter()
            .map(|(w, &df)| (w.clone(), (((nd_f + 1.0) / (df as f64 + 1.0)).ln() + 1.0) as f32))
            .collect();

        let t_given_s = SparseAlignTable::fit(&pairs, n_iter, 8e-4);
        let rev_pairs: Vec<(Vec<String>, Vec<String>)> =
            pairs.iter().map(|(s, t)| (t.clone(), s.clone())).collect();
        let s_given_t = SparseAlignTable::fit(&rev_pairs, n_iter, 8e-4);

        let filt_pairs: Vec<(Vec<String>, Vec<String>)> = src_aug_pairs
            .into_iter()
            .zip(tgt_aug_pairs.into_iter())
            .map(|(sa, ta)| {
                let sf = sa
                    .into_iter()
                    .filter(|w| src_aug_df.get(w).copied().unwrap_or(0) >= 2)
                    .collect();
                let tf = ta
                    .into_iter()
                    .filter(|w| tgt_aug_df.get(w).copied().unwrap_or(0) >= 2)
                    .collect();
                (sf, tf)
            })
            .collect();
        let st_given_s = SparseAlignTable::fit(&filt_pairs, 2, 8e-4);
        let rev_filt: Vec<(Vec<String>, Vec<String>)> = filt_pairs
            .iter()
            .map(|(s, t)| (t.clone(), s.clone()))
            .collect();
        let ss_given_t = SparseAlignTable::fit(&rev_filt, 2, 8e-4);

        Self {
            n_docs,
            src_df,
            tgt_df,
            src_idf,
            tgt_idf,
            src_aug_df,
            tgt_aug_df,
            t_given_s,
            s_given_t,
            st_given_s,
            ss_given_t,
        }
    }

    /// Return `(fwd_lp, rev_lp, neg_miss_max, neg_forgn_max, neg_entity_miss, neg_entity_forgn)`.
    pub fn score_pair(&self, st: &[String], tt: &[String]) -> (f64, f64, f64, f64, f64, f64) {
        let s_uniq = unique_ordered(st);
        let t_uniq = unique_ordered(tt);
        if s_uniq.is_empty() || t_uniq.is_empty() {
            return (-11.0, -11.0, -1.0, -1.0, -1.0, -1.0);
        }

        let s_aug_u = unique_ordered(&morph_views(&s_uniq));
        let t_aug_u = unique_ordered(&morph_views(&t_uniq));

        let inv_te = 1.0 / (t_uniq.len() + 1) as f64;
        let inv_se = 1.0 / (s_uniq.len() + 1) as f64;

        let mut fwd_num = 0.0f64;
        let mut fwd_den = 0.0f64;
        let mut miss_max = 0.0f64;
        let mut ent_miss = 0.0f64;

        for s in &s_uniq {
            let idf = self.src_idf.get(s.as_str()).copied().unwrap_or(5.5) as f64;
            let lp = if let Some((sid, row)) = self.t_given_s.get_row(s.as_str()) {
                let mut sum_p = {
                    let p0 = self.t_given_s.lookup_in_row(row, "<NULL>");
                    if p0 > 0.0 { p0 } else { 1e-5 }
                };
                for t in &t_uniq {
                    let pr = self.t_given_s.lookup_in_row(row, t.as_str());
                    sum_p += if pr > 0.0 { pr } else { 1e-5 };
                }
                let p_avg = sum_p * inv_te;
                let df = self.src_df.get(s.as_str()).copied().unwrap_or(0);
                if df >= 2 {
                    let conf = self.t_given_s.best_conf[sid] as f64;
                    let mut have = 0.0f64;
                    for t in &t_uniq {
                        let pr = self.t_given_s.lookup_in_row(row, t.as_str());
                        if pr > have {
                            have = pr;
                        }
                    }
                    if let Some((_, st_row)) = self.st_given_s.get_row(s.as_str()) {
                        for ta in &t_aug_u {
                            let pr = self.st_given_s.lookup_in_row(st_row, ta.as_str());
                            if pr > have {
                                have = pr;
                            }
                        }
                    }
                    let m = (conf - have).max(0.0);
                    if m > miss_max {
                        miss_max = m;
                    }
                    if idf >= 4.2 {
                        let em = m * (idf / 6.0);
                        if em > ent_miss {
                            ent_miss = em;
                        }
                    }
                }
                (p_avg.max(1e-6)).ln()
            } else {
                -11.5
            };
            fwd_num += lp * idf;
            fwd_den += idf;
        }

        let mut rev_num = 0.0f64;
        let mut rev_den = 0.0f64;
        let mut forgn_max = 0.0f64;
        let mut ent_forgn = 0.0f64;

        for t in &t_uniq {
            let idf = self.tgt_idf.get(t.as_str()).copied().unwrap_or(5.5) as f64;
            let lp = if let Some((tid, row)) = self.s_given_t.get_row(t.as_str()) {
                let mut sum_p = {
                    let p0 = self.s_given_t.lookup_in_row(row, "<NULL>");
                    if p0 > 0.0 { p0 } else { 1e-5 }
                };
                for s in &s_uniq {
                    let pr = self.s_given_t.lookup_in_row(row, s.as_str());
                    sum_p += if pr > 0.0 { pr } else { 1e-5 };
                }
                let p_avg = sum_p * inv_se;
                let df = self.tgt_df.get(t.as_str()).copied().unwrap_or(0);
                if df >= 2 {
                    let conf = self.s_given_t.best_conf[tid] as f64;
                    let mut have = 0.0f64;
                    for s in &s_uniq {
                        let pr = self.s_given_t.lookup_in_row(row, s.as_str());
                        if pr > have {
                            have = pr;
                        }
                    }
                    if let Some((_, ss_row)) = self.ss_given_t.get_row(t.as_str()) {
                        for sa in &s_aug_u {
                            let pr = self.ss_given_t.lookup_in_row(ss_row, sa.as_str());
                            if pr > have {
                                have = pr;
                            }
                        }
                    }
                    let fg = (conf - have).max(0.0);
                    if fg > forgn_max {
                        forgn_max = fg;
                    }
                    if idf >= 4.2 {
                        let ef = fg * (idf / 6.0);
                        if ef > ent_forgn {
                            ent_forgn = ef;
                        }
                    }
                }
                (p_avg.max(1e-6)).ln()
            } else {
                let stripped = strip_marks(t.as_str());
                let sk = format!("k:{stripped}");
                let s_chars: Vec<char> = stripped.chars().collect();
                let pref_str: String = if s_chars.len() >= 5 {
                    s_chars[..4].iter().collect()
                } else {
                    t.chars().take(4).collect()
                };
                let pref = format!("p:{pref_str}");
                for stem in [&sk, &pref] {
                    if self.tgt_aug_df.get(stem.as_str()).copied().unwrap_or(0) >= 3 {
                        if let Some((stem_id, ss_row)) = self.ss_given_t.get_row(stem.as_str()) {
                            let conf = self.ss_given_t.best_conf[stem_id] as f64;
                            let mut have = 0.0f64;
                            for sa in &s_aug_u {
                                let pr = self.ss_given_t.lookup_in_row(ss_row, sa.as_str());
                                if pr > have {
                                    have = pr;
                                }
                            }
                            let fg = (conf - have).max(0.0) * 0.85;
                            if fg > ent_forgn {
                                ent_forgn = fg;
                            }
                        }
                    }
                }
                -11.5
            };
            rev_num += lp * idf;
            rev_den += idf;
        }

        (
            fwd_num / fwd_den.max(1e-6),
            rev_num / rev_den.max(1e-6),
            -miss_max,
            -forgn_max,
            -ent_miss,
            -ent_forgn,
        )
    }
}

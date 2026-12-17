use ahash::AHashMap;
use serde::{Deserialize, Serialize};

#[inline]
fn fnv1a_32(s: &str) -> u32 {
    let mut h = 2166136261u32;
    for b in s.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(16777619);
    }
    h
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline]
fn ngram_hash(slice: &[u32]) -> u64 {
    let mut h = 0x9e3779b97f4a7c15u64 ^ (slice.len() as u64);
    for &tok in slice {
        h = mix64(h ^ (tok as u64).wrapping_add(0x517cc1b727220a95));
    }
    h
}

#[inline]
fn multiset_overlap_sorted(a: &[u64], b: &[u64]) -> usize {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut ov = 0usize;
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            ov += 1;
            i += 1;
            j += 1;
        } else if a[i] < b[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    ov
}

/// Smoothed sentence BLEU-1..4 with brevity penalty over integer token IDs.
/// Matches `(ov_n + 0.5) / (q_total_n + 1.0)` geometric average times BP.
pub fn bleu_smooth_ids(q: &[u32], a: &[u32]) -> f64 {
    let ql = q.len();
    let al = a.len();
    if ql == 0 || al == 0 {
        return 0.0;
    }

    let mut log_p = 0.0f64;
    let mut q_buf = Vec::with_capacity(ql);
    let mut a_buf = Vec::with_capacity(al);

    for n in 1usize..=4 {
        let q_tot = ql.saturating_sub(n - 1);
        let a_tot = al.saturating_sub(n - 1);
        let ov = if q_tot > 0 && a_tot > 0 {
            q_buf.clear();
            a_buf.clear();
            for i in 0..q_tot {
                q_buf.push(ngram_hash(&q[i..i + n]));
            }
            for j in 0..a_tot {
                a_buf.push(ngram_hash(&a[j..j + n]));
            }
            q_buf.sort_unstable();
            a_buf.sort_unstable();
            multiset_overlap_sorted(&q_buf, &a_buf)
        } else {
            0
        };
        let p = (ov as f64 + 0.5) / (q_tot as f64 + 1.0);
        log_p += 0.25 * p.ln();
    }

    let bp = if ql > al {
        1.0
    } else {
        (1.0 - (al as f64) / (ql as f64)).exp()
    };
    bp * log_p.exp()
}

fn rank_with_ties(xs: &[f64]) -> Vec<f64> {
    let n = xs.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| xs[a].partial_cmp(&xs[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut ranks = vec![0.0f64; n];
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && (xs[order[j]] - xs[order[i]]).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = 0.5 * ((i + 1) as f64 + j as f64);
        for k in i..j {
            ranks[order[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

/// Tie-averaged Spearman rank correlation across two equal-length vectors.
pub fn spearman_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len().min(ys.len());
    if n < 3 {
        return 0.0;
    }
    let rx = rank_with_ties(&xs[..n]);
    let ry = rank_with_ties(&ys[..n]);
    let nf = n as f64;
    let mx = rx.iter().sum::<f64>() / nf;
    let my = ry.iter().sum::<f64>() / nf;
    let mut num = 0.0f64;
    let mut dx = 0.0f64;
    let mut dy = 0.0f64;
    for i in 0..n {
        let a = rx[i] - mx;
        let b = ry[i] - my;
        num += a * b;
        dx += a * a;
        dy += b * b;
    }
    if dx > 1e-12 && dy > 1e-12 {
        (num / (dx * dy).sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn encode_query(toks: &[String], vocab: &AHashMap<String, u32>) -> Vec<u32> {
    toks.iter()
        .map(|w| {
            vocab
                .get(w.as_str())
                .copied()
                .unwrap_or_else(|| 0x8000_0000u32 | (fnv1a_32(w) & 0x7fff_ffff))
        })
        .collect()
}

/// Compact in-language token-ID index for `LENS_BLEU_RANK`:
/// profiles source vs source anchors and candidate vs matching target anchors via smoothed BLEU-1..4,
/// then compares the two anchor-profile arrays via tie-averaged Spearman rank correlation.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BleuAnchorBank {
    pub src_vocab: AHashMap<String, u32>,
    pub tgt_vocab: AHashMap<String, u32>,
    pub src_docs: Vec<Vec<u32>>,
    pub tgt_docs: Vec<Vec<u32>>,
}

impl BleuAnchorBank {
    pub fn fit(src_toks: &[Vec<String>], tgt_toks: &[Vec<String>]) -> Self {
        let n = src_toks.len().min(tgt_toks.len());
        let mut src_vocab: AHashMap<String, u32> = AHashMap::new();
        let mut tgt_vocab: AHashMap<String, u32> = AHashMap::new();
        let mut src_docs = Vec::with_capacity(n);
        let mut tgt_docs = Vec::with_capacity(n);

        for i in 0..n {
            let mut sd = Vec::with_capacity(src_toks[i].len());
            for w in &src_toks[i] {
                let next = src_vocab.len() as u32;
                let id = *src_vocab.entry(w.clone()).or_insert(next);
                sd.push(id);
            }
            src_docs.push(sd);

            let mut td = Vec::with_capacity(tgt_toks[i].len());
            for w in &tgt_toks[i] {
                let next = tgt_vocab.len() as u32;
                let id = *tgt_vocab.entry(w.clone()).or_insert(next);
                td.push(id);
            }
            tgt_docs.push(td);
        }

        Self {
            src_vocab,
            tgt_vocab,
            src_docs,
            tgt_docs,
        }
    }

    pub fn source_profile(&self, sw: &[String], anchors: &[usize]) -> Vec<f64> {
        let q_s = encode_query(sw, &self.src_vocab);
        anchors
            .iter()
            .filter_map(|&anc| self.src_docs.get(anc).map(|a| bleu_smooth_ids(&q_s, a)))
            .collect()
    }

    pub fn score_candidate_with_source_vec(
        &self,
        tw: &[String],
        anchors: &[usize],
        v_s: &[f64],
    ) -> f64 {
        if v_s.len() < 3 || self.tgt_docs.is_empty() {
            return 0.0;
        }
        let q_t = encode_query(tw, &self.tgt_vocab);
        let mut v_t = Vec::with_capacity(v_s.len());
        let mut v_s_eff = Vec::with_capacity(v_s.len());
        let mut src_pos = 0usize;
        for &anc in anchors {
            if self.src_docs.get(anc).is_some() {
                if let Some(a_t) = self.tgt_docs.get(anc) {
                    if let Some(&sv) = v_s.get(src_pos) {
                        v_s_eff.push(sv);
                        v_t.push(bleu_smooth_ids(&q_t, a_t));
                    }
                }
                src_pos += 1;
            }
        }
        spearman_corr(&v_s_eff, &v_t)
    }

    pub fn score_with_anchors(&self, sw: &[String], tw: &[String], anchors: &[usize]) -> f64 {
        let v_s = self.source_profile(sw, anchors);
        self.score_candidate_with_source_vec(tw, anchors, &v_s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bleu_smooth_and_spearman_properties() {
        let q = vec![1, 2, 3, 4, 5, 6];
        let same = vec![1, 2, 3, 4, 5, 6];
        let partial = vec![1, 2, 9, 4, 5, 10];
        let disj = vec![11, 12, 13, 14, 15, 16];
        let b_same = bleu_smooth_ids(&q, &same);
        let b_part = bleu_smooth_ids(&q, &partial);
        let b_disj = bleu_smooth_ids(&q, &disj);
        assert!(b_same > b_part && b_part > b_disj && b_disj > 0.0);

        // Exact tie-averaged Spearman
        assert!((spearman_corr(&[1.0, 2.0, 2.0, 4.0], &[10.0, 20.0, 20.0, 40.0]) - 1.0).abs() < 1e-12);
        assert!((spearman_corr(&[1.0, 2.0, 3.0, 4.0], &[40.0, 30.0, 20.0, 10.0]) + 1.0).abs() < 1e-12);
    }
}

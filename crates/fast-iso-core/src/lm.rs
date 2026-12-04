use ahash::AHashMap;
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

/// Compact Witten-Bell interpolated codepoint 4-gram language model (`FastChar4LM`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastChar4LM {
    pub uni: AHashMap<char, u32>,
    pub tot_c: u64,
    pub u_denom: f64,
    // Context -> (total_count, unique_continuations, continuation_counts)
    pub c2: AHashMap<char, (u32, u32, AHashMap<char, u32>)>,
    pub c3: AHashMap<(char, char), (u32, u32, AHashMap<char, u32>)>,
    pub c4: AHashMap<(char, char, char), (u32, u32, AHashMap<char, u32>)>,
}

impl FastChar4LM {
    pub fn fit(texts: &[String], max_texts: usize) -> Self {
        let sampled: Vec<&str> = if texts.len() > max_texts && max_texts > 0 {
            let step = texts.len() as f64 / max_texts as f64;
            (0..max_texts)
                .map(|i| texts[(i as f64 * step) as usize].as_str())
                .collect()
        } else {
            texts.iter().map(|s| s.as_str()).collect()
        };

        let mut uni: AHashMap<char, u32> = AHashMap::new();
        let mut tot_c: u64 = 0;
        let mut c2: AHashMap<char, (u32, u32, AHashMap<char, u32>)> = AHashMap::new();
        let mut c3: AHashMap<(char, char), (u32, u32, AHashMap<char, u32>)> = AHashMap::new();
        let mut c4: AHashMap<(char, char, char), (u32, u32, AHashMap<char, u32>)> = AHashMap::new();

        for raw in sampled {
            let t: String = raw.nfkc().collect();
            if t.is_empty() {
                continue;
            }
            let mut s: Vec<char> = Vec::with_capacity(t.chars().count() + 4);
            s.push('\x02');
            s.push('\x02');
            s.push('\x02');
            s.extend(t.chars());
            s.push('\x03');

            for i in 3..s.len() {
                let ch = s[i];
                *uni.entry(ch).or_insert(0) += 1;
                tot_c += 1;

                let k1 = s[i - 1];
                let e2 = c2.entry(k1).or_insert_with(|| (0, 0, AHashMap::new()));
                e2.0 += 1;
                *e2.2.entry(ch).or_insert(0) += 1;

                let k2 = (s[i - 2], s[i - 1]);
                let e3 = c3.entry(k2).or_insert_with(|| (0, 0, AHashMap::new()));
                e3.0 += 1;
                *e3.2.entry(ch).or_insert(0) += 1;

                let k3 = (s[i - 3], s[i - 2], s[i - 1]);
                let e4 = c4.entry(k3).or_insert_with(|| (0, 0, AHashMap::new()));
                e4.0 += 1;
                *e4.2.entry(ch).or_insert(0) += 1;
            }
        }

        for entry in c2.values_mut() {
            entry.1 = entry.2.len() as u32;
        }
        for entry in c3.values_mut() {
            entry.1 = entry.2.len() as u32;
        }
        for entry in c4.values_mut() {
            entry.1 = entry.2.len() as u32;
        }

        let v = uni.len().max(1) as f64;
        let u_denom = tot_c as f64 + 0.5 * v;

        Self {
            uni,
            tot_c,
            u_denom,
            c2,
            c3,
            c4,
        }
    }

    /// Return `(total_bits, bpc, max_win4_bpc)`.
    pub fn score_text(&self, text: &str) -> (f64, f64, f64) {
        let t: String = text.nfkc().collect();
        if t.is_empty() {
            return (0.0, 12.0, 12.0);
        }
        let mut s: Vec<char> = Vec::with_capacity(t.chars().count() + 4);
        s.push('\x02');
        s.push('\x02');
        s.push('\x02');
        s.extend(t.chars());
        s.push('\x03');

        let mut surps = Vec::with_capacity(s.len().saturating_sub(3));
        let mut tot_bits = 0.0f64;

        for i in 3..s.len() {
            let ch = s[i];
            let mut p = (self.uni.get(&ch).copied().unwrap_or(0) as f64 + 0.5) / self.u_denom;

            if let Some((tot, u, map)) = self.c2.get(&s[i - 1]) {
                let tf = *tot as f64;
                let lam = tf / (tf + *u as f64 + 1.0);
                let cnt = map.get(&ch).copied().unwrap_or(0) as f64;
                p = lam * (cnt / tf) + (1.0 - lam) * p;
            }
            if let Some((tot, u, map)) = self.c3.get(&(s[i - 2], s[i - 1])) {
                let tf = *tot as f64;
                let lam = tf / (tf + *u as f64 + 1.0);
                let cnt = map.get(&ch).copied().unwrap_or(0) as f64;
                p = lam * (cnt / tf) + (1.0 - lam) * p;
            }
            if let Some((tot, u, map)) = self.c4.get(&(s[i - 3], s[i - 2], s[i - 1])) {
                let tf = *tot as f64;
                let lam = tf / (tf + *u as f64 + 1.0);
                let cnt = map.get(&ch).copied().unwrap_or(0) as f64;
                p = lam * (cnt / tf) + (1.0 - lam) * p;
            }

            let b = -(p.max(1e-12)).log2();
            surps.push(b);
            tot_bits += b;
        }

        let n = surps.len();
        let bpc = tot_bits / n as f64;
        let max_w4 = if n >= 4 {
            let mut w = surps[0] + surps[1] + surps[2] + surps[3];
            let mut mx = w;
            for i in 4..n {
                w += surps[i] - surps[i - 4];
                if w > mx {
                    mx = w;
                }
            }
            mx * 0.25
        } else {
            surps.iter().copied().fold(0.0f64, f64::max)
        };

        (tot_bits, bpc, max_w4)
    }

    /// Score a single surface token with space boundaries (`" <token> "`) returning `(mean_bpc, max_win4_bpc)`.
    /// Useful for script-blind orthographic/gibberish localization even on OOV tokens.
    pub fn score_single_token(&self, token: &str) -> (f64, f64) {
        let t: String = token.nfkc().collect();
        if t.is_empty() {
            return (0.0, 0.0);
        }
        let mut s: Vec<char> = Vec::with_capacity(t.chars().count() + 4);
        s.push(' ');
        s.push(' ');
        s.push(' ');
        s.extend(t.chars());
        s.push(' ');

        let mut surps = Vec::with_capacity(s.len().saturating_sub(3));
        let mut tot_bits = 0.0f64;

        for i in 3..s.len() {
            let ch = s[i];
            let mut p = (self.uni.get(&ch).copied().unwrap_or(0) as f64 + 0.5) / self.u_denom;

            if let Some((tot, u, map)) = self.c2.get(&s[i - 1]) {
                let tf = *tot as f64;
                let lam = tf / (tf + *u as f64 + 1.0);
                let cnt = map.get(&ch).copied().unwrap_or(0) as f64;
                p = lam * (cnt / tf) + (1.0 - lam) * p;
            }
            if let Some((tot, u, map)) = self.c3.get(&(s[i - 2], s[i - 1])) {
                let tf = *tot as f64;
                let lam = tf / (tf + *u as f64 + 1.0);
                let cnt = map.get(&ch).copied().unwrap_or(0) as f64;
                p = lam * (cnt / tf) + (1.0 - lam) * p;
            }
            if let Some((tot, u, map)) = self.c4.get(&(s[i - 3], s[i - 2], s[i - 1])) {
                let tf = *tot as f64;
                let lam = tf / (tf + *u as f64 + 1.0);
                let cnt = map.get(&ch).copied().unwrap_or(0) as f64;
                p = lam * (cnt / tf) + (1.0 - lam) * p;
            }

            let b = -(p.max(1e-12)).log2();
            surps.push(b);
            tot_bits += b;
        }

        let n = surps.len().max(1);
        let bpc = tot_bits / n as f64;
        let max_w4 = if surps.len() >= 4 {
            let mut w = surps[0] + surps[1] + surps[2] + surps[3];
            let mut mx = w;
            for i in 4..surps.len() {
                w += surps[i] - surps[i - 4];
                if w > mx {
                    mx = w;
                }
            }
            mx * 0.25
        } else {
            surps.iter().copied().fold(0.0f64, f64::max)
        };
        (bpc, max_w4)
    }
}

/// Bidirectional word bigram LM (`FastBidiWordLM`) using integer token IDs for compact memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FastBidiWordLM {
    pub vocab: AHashMap<String, u32>,
    pub uni: Vec<u32>,
    pub total: u64,
    pub u_denom: f64,
    /// Forward: prev_id -> (total, unique, map[next_id -> count])
    pub f_bi: Vec<(u32, u32, AHashMap<u32, u32>)>,
    /// Backward: next_id -> (total, unique, map[prev_id -> count])
    pub b_bi: Vec<(u32, u32, AHashMap<u32, u32>)>,
}

const BOS_ID: u32 = 0;
const EOS_ID: u32 = 1;

impl FastBidiWordLM {
    pub fn fit(tok_lists: &[Vec<String>]) -> Self {
        let mut vocab: AHashMap<String, u32> = AHashMap::new();
        vocab.insert("<BOS>".to_string(), BOS_ID);
        vocab.insert("<EOS>".to_string(), EOS_ID);

        let mut uni: Vec<u32> = vec![0, 0];
        let mut f_bi: Vec<(u32, u32, AHashMap<u32, u32>)> =
            vec![(0, 0, AHashMap::new()), (0, 0, AHashMap::new())];
        let mut b_bi: Vec<(u32, u32, AHashMap<u32, u32>)> =
            vec![(0, 0, AHashMap::new()), (0, 0, AHashMap::new())];
        let mut total: u64 = 0;

        for toks in tok_lists {
            let mut prev = BOS_ID;
            for tok in toks {
                let wid = if let Some(&id) = vocab.get(tok) {
                    id
                } else {
                    let id = vocab.len() as u32;
                    vocab.insert(tok.clone(), id);
                    uni.push(0);
                    f_bi.push((0, 0, AHashMap::new()));
                    b_bi.push((0, 0, AHashMap::new()));
                    id
                };
                uni[wid as usize] += 1;
                total += 1;
                f_bi[prev as usize].0 += 1;
                *f_bi[prev as usize].2.entry(wid).or_insert(0) += 1;
                b_bi[wid as usize].0 += 1;
                *b_bi[wid as usize].2.entry(prev).or_insert(0) += 1;
                prev = wid;
            }
            // <EOS> transition
            uni[EOS_ID as usize] += 1;
            total += 1;
            f_bi[prev as usize].0 += 1;
            *f_bi[prev as usize].2.entry(EOS_ID).or_insert(0) += 1;
            b_bi[EOS_ID as usize].0 += 1;
            *b_bi[EOS_ID as usize].2.entry(prev).or_insert(0) += 1;
        }

        for entry in &mut f_bi {
            entry.1 = entry.2.len() as u32;
        }
        for entry in &mut b_bi {
            entry.1 = entry.2.len() as u32;
        }

        // Count V = number of words with uni > 0 (matches Python len(self.uni), where <BOS> is never added)
        let v = uni.iter().filter(|&&c| c > 0).count().max(1) as f64;
        let u_denom = total as f64 + 0.1 * (v + 1.0);

        Self {
            vocab,
            uni,
            total,
            u_denom,
            f_bi,
            b_bi,
        }
    }

    /// Return `(bidi_mean_surp, max_seam_surp, oov_frac)`.
    pub fn score_tokens(&self, toks: &[String]) -> (f64, f64, f64) {
        if toks.is_empty() {
            return (16.0, 16.0, 1.0);
        }
        let seams = self.seam_surprisals(toks);
        let tot_s: f64 = seams.iter().sum();
        let max_s = seams.iter().copied().fold(0.0f64, f64::max);
        let oov_cnt = toks
            .iter()
            .filter(|w| {
                self.vocab
                    .get(w.as_str())
                    .map(|&id| self.uni[id as usize] == 0)
                    .unwrap_or(true)
            })
            .count();
        (tot_s / seams.len() as f64, max_s, oov_cnt as f64 / toks.len() as f64)
    }

    /// Return per-seam surprisal for each adjacent pair in `[<BOS>, ...toks, <EOS>]` (len = toks.len() + 1).
    pub fn seam_surprisals(&self, toks: &[String]) -> Vec<f64> {
        let mut seq: Vec<Option<u32>> = Vec::with_capacity(toks.len() + 2);
        seq.push(Some(BOS_ID));
        for w in toks {
            seq.push(self.vocab.get(w.as_str()).copied());
        }
        seq.push(Some(EOS_ID));

        let mut seams = Vec::with_capacity(toks.len() + 1);
        for i in 1..seq.len() {
            let p_id = seq[i - 1];
            let w_id = seq[i];

            let w_uni = w_id.map(|id| self.uni[id as usize]).unwrap_or(0) as f64;
            let p1 = (w_uni + 0.1) / self.u_denom;
            let pf = if let Some(pid) = p_id {
                let (ft, fu, ref fmap) = self.f_bi[pid as usize];
                if ft > 0 {
                    let ftf = ft as f64;
                    let lam = ftf / (ftf + fu as f64 + 1.0);
                    let cnt = w_id
                        .and_then(|wid| fmap.get(&wid).copied())
                        .unwrap_or(0) as f64;
                    lam * (cnt / ftf) + (1.0 - lam) * p1
                } else {
                    p1
                }
            } else {
                p1
            };

            let p_uni = p_id.map(|id| self.uni[id as usize]).unwrap_or(0) as f64;
            let p1b = (p_uni + 0.1) / self.u_denom;
            let pb = if let Some(wid) = w_id {
                let (bt, bu, ref bmap) = self.b_bi[wid as usize];
                if bt > 0 {
                    let btf = bt as f64;
                    let lam = btf / (btf + bu as f64 + 1.0);
                    let cnt = p_id
                        .and_then(|pid| bmap.get(&pid).copied())
                        .unwrap_or(0) as f64;
                    lam * (cnt / btf) + (1.0 - lam) * p1b
                } else {
                    p1b
                }
            } else {
                p1b
            };

            let s = -0.5 * ((pf.max(1e-12)).log2() + (pb.max(1e-12)).log2());
            seams.push(s);
        }
        seams
    }
}

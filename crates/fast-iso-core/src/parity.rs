use ahash::{AHashMap, AHashSet};
use serde::{Deserialize, Serialize};

use crate::text::{extract_numbers, has_exclam, has_question, is_affix_only_edit};

/// An auto-discovered cross-lingual allomorph equivalence class (e.g. negation, quantifier, pronoun switch).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParityPole {
    pub src_words: Vec<String>,
    pub tgt_words: Vec<String>,
    pub phi: f32,
}

#[derive(Debug, Clone, Default)]
pub struct ParitySurfaceScore {
    pub parity_score: f64,
    pub surface_score: f64,
    pub typo_score: f64,
    pub num_penalty: f64,
    pub punct_penalty: f64,
    pub bleed_penalty: f64,
    pub foreign_char_penalty: f64,
    pub delim_penalty: f64,
    pub worst_typo_token: Option<(usize, String, String)>,
    pub worst_bleed_token: Option<String>,
    pub parity_breaks: Vec<(String, String, f32)>,
}

/// Zero-training Allosteric Parity Switches + Morphology-Safe Edit-1 Typo Index + Surface Conservation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParityAndSurface {
    pub poles: Vec<ParityPole>,
    pub t_df: AHashMap<String, u32>,
    /// Source token DF (kept for df >= 2) for untranslated source-language bleed detection.
    #[serde(default)]
    pub s_df: AHashMap<String, u32>,
    /// Target character inventory counts for unseen target-alphabet / script-leak detection.
    #[serde(default)]
    pub t_char_cnt: AHashMap<char, u32>,
    #[serde(default)]
    pub t_char_tot: u64,
    /// SymSpell 1-delete signature -> top frequent target words `(word, df)`.
    pub del_idx: AHashMap<String, Vec<(String, u32)>>,
    pub q_phi: f32,
    pub e_phi: f32,
    #[serde(default)]
    pub quote_phi: f32,
    #[serde(default)]
    pub term_punct_rate: f32,
}

#[inline]
fn has_quote(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '"' | '“' | '”' | '«' | '»' | '„' | '‟' | '‹' | '›' | '「' | '」' | '『' | '』'
        )
    })
}

#[inline]
fn has_terminal_punct(s: &str) -> bool {
    s.trim_end().chars().last().is_some_and(|c| {
        matches!(
            c,
            '.' | '!' | '?' | '。' | '！' | '？' | '؛' | '…' | '»' | '”' | '"' | '\'' | ')' | ']' | '」' | '』'
        )
    })
}

#[inline]
fn calc_phi(tp: usize, a: usize, b: usize, n: usize) -> f64 {
    if n < 20 || a == 0 || b == 0 || a >= n || b >= n {
        return 0.0;
    }
    let nf = n as f64;
    let af = a as f64;
    let bf = b as f64;
    let num = nf * (tp as f64) - af * bf;
    let den = (af * (nf - af) * bf * (nf - bf)).sqrt();
    if den > 1e-12 { num / den } else { 0.0 }
}

impl ParityAndSurface {
    pub fn fit(
        src_texts: &[String],
        tgt_texts: &[String],
        src_toks: &[Vec<String>],
        tgt_toks: &[Vec<String>],
    ) -> Self {
        let n = src_toks.len().min(tgt_toks.len()).min(src_texts.len()).min(tgt_texts.len());
        let mut s_post: AHashMap<String, Vec<u32>> = AHashMap::new();
        let mut t_post: AHashMap<String, Vec<u32>> = AHashMap::new();

        let mut q_s = 0usize;
        let mut q_t = 0usize;
        let mut q_both = 0usize;
        let mut e_s = 0usize;
        let mut e_t = 0usize;
        let mut e_both = 0usize;
        let mut qt_s = 0usize;
        let mut qt_t = 0usize;
        let mut qt_both = 0usize;
        let mut term_t = 0usize;
        let mut t_char_cnt: AHashMap<char, u32> = AHashMap::new();
        let mut t_char_tot = 0u64;

        for d in 0..n {
            let s_set: AHashSet<&str> = src_toks[d].iter().map(|s| s.as_str()).collect();
            for s in s_set {
                s_post.entry(s.to_string()).or_default().push(d as u32);
            }
            let t_set: AHashSet<&str> = tgt_toks[d].iter().map(|s| s.as_str()).collect();
            for t in t_set {
                t_post.entry(t.to_string()).or_default().push(d as u32);
            }
            let qs = has_question(&src_texts[d]);
            let qt = has_question(&tgt_texts[d]);
            if qs { q_s += 1; }
            if qt { q_t += 1; }
            if qs && qt { q_both += 1; }

            let es = has_exclam(&src_texts[d]);
            let et = has_exclam(&tgt_texts[d]);
            if es { e_s += 1; }
            if et { e_t += 1; }
            if es && et { e_both += 1; }

            let sq = has_quote(&src_texts[d]);
            let tq = has_quote(&tgt_texts[d]);
            if sq { qt_s += 1; }
            if tq { qt_t += 1; }
            if sq && tq { qt_both += 1; }

            if has_terminal_punct(&tgt_texts[d]) {
                term_t += 1;
            }
            for ch in tgt_texts[d].chars() {
                if !ch.is_whitespace() {
                    *t_char_cnt.entry(ch).or_insert(0) += 1;
                    t_char_tot += 1;
                }
            }
        }

        let q_phi = calc_phi(q_both, q_s, q_t, n) as f32;
        let e_phi = calc_phi(e_both, e_s, e_t, n) as f32;
        let quote_phi = calc_phi(qt_both, qt_s, qt_t, n) as f32;
        let term_punct_rate = if n > 0 { term_t as f32 / n as f32 } else { 0.0 };

        let t_df: AHashMap<String, u32> = t_post
            .iter()
            .map(|(w, p)| (w.clone(), p.len() as u32))
            .collect();
        let s_df: AHashMap<String, u32> = s_post
            .iter()
            .filter(|(_, p)| p.len() >= 2)
            .map(|(w, p)| (w.clone(), p.len() as u32))
            .collect();

        // --- 1. Greedy Phi-Maximizing Allomorph Parity Pole Discovery ---
        let mut poles = Vec::new();
        if n >= 100 {
            let min_t = ((0.008 * n as f64) as usize).max(15);
            let min_s = ((0.003 * n as f64) as usize).max(10);
            let max_f = (0.55 * n as f64) as usize;

            let mut cand_t: Vec<(&str, &[u32])> = t_post
                .iter()
                .filter(|(_, p)| p.len() >= min_t && p.len() <= max_f)
                .map(|(w, p)| (w.as_str(), p.as_slice()))
                .collect();
            cand_t.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(b.0)));

            let cand_s: Vec<(&str, &[u32])> = s_post
                .iter()
                .filter(|(_, p)| p.len() >= min_s && p.len() <= max_f)
                .map(|(w, p)| (w.as_str(), p.as_slice()))
                .collect();

            let mut used_t: AHashSet<&str> = AHashSet::new();
            let mut raw_poles: Vec<ParityPole> = Vec::new();
            let mut t_mask = vec![0u8; n];
            let mut s_mask = vec![0u8; n];

            for &(t0, tp0) in cand_t.iter().take(60) {
                if used_t.contains(t0) {
                    continue;
                }
                t_mask.fill(0);
                for &d in tp0 {
                    t_mask[d as usize] = 1;
                }
                let mut t_cnt = tp0.len();
                let mut t_set: Vec<&str> = vec![t0];

                // Candidate source triggers with overlap >= 10 and precision >= 0.45
                let mut s_cands: Vec<(&str, &[u32], usize)> = Vec::new();
                for &(sw, sp) in &cand_s {
                    let mut ov = 0usize;
                    for &d in sp {
                        if t_mask[d as usize] != 0 {
                            ov += 1;
                        }
                    }
                    if ov >= 10 && (ov as f64 / sp.len() as f64) >= 0.45 {
                        s_cands.push((sw, sp, ov));
                    }
                }
                if s_cands.is_empty() {
                    continue;
                }
                s_cands.sort_by(|a, b| b.2.cmp(&a.2));

                // Greedy add source allomorphs that strictly increase set-level phi
                s_mask.fill(0);
                let mut s_set: Vec<&str> = Vec::new();
                let mut s_cnt = 0usize;
                let mut tp = 0usize;
                let mut best_phi = 0.0f64;

                for &(sw, sp, _) in s_cands.iter().take(25) {
                    let mut add_s = 0usize;
                    let mut add_tp = 0usize;
                    for &d in sp {
                        if s_mask[d as usize] == 0 {
                            add_s += 1;
                            if t_mask[d as usize] != 0 {
                                add_tp += 1;
                            }
                        }
                    }
                    let new_phi = calc_phi(tp + add_tp, s_cnt + add_s, t_cnt, n);
                    if new_phi > best_phi + 0.005 {
                        s_set.push(sw);
                        for &d in sp {
                            if s_mask[d as usize] == 0 {
                                s_mask[d as usize] = 1;
                                s_cnt += 1;
                                if t_mask[d as usize] != 0 {
                                    tp += 1;
                                }
                            }
                        }
                        best_phi = new_phi;
                    }
                }
                if best_phi < 0.55 {
                    continue;
                }

                // Greedy add target allomorphs that strictly increase phi (e.g. "no", "cannot" joining "not")
                for &(tw, tpl) in &cand_t {
                    if used_t.contains(tw) || t_set.contains(&tw) {
                        continue;
                    }
                    let mut add_t = 0usize;
                    let mut add_tp = 0usize;
                    for &d in tpl {
                        if t_mask[d as usize] == 0 {
                            add_t += 1;
                            if s_mask[d as usize] != 0 {
                                add_tp += 1;
                            }
                        }
                    }
                    if add_tp < 8 {
                        continue;
                    }
                    let new_phi = calc_phi(tp + add_tp, s_cnt, t_cnt + add_t, n);
                    if new_phi > best_phi + 0.005 {
                        t_set.push(tw);
                        for &d in tpl {
                            if t_mask[d as usize] == 0 {
                                t_mask[d as usize] = 1;
                                t_cnt += 1;
                                if s_mask[d as usize] != 0 {
                                    tp += 1;
                                }
                            }
                        }
                        best_phi = new_phi;
                    }
                }

                // Second pass: add any newly uncovered source allomorphs
                for &(sw, sp) in &cand_s {
                    if s_set.contains(&sw) {
                        continue;
                    }
                    let mut add_s = 0usize;
                    let mut add_tp = 0usize;
                    for &d in sp {
                        if s_mask[d as usize] == 0 {
                            add_s += 1;
                            if t_mask[d as usize] != 0 {
                                add_tp += 1;
                            }
                        }
                    }
                    if add_tp < 8 {
                        continue;
                    }
                    let new_phi = calc_phi(tp + add_tp, s_cnt + add_s, t_cnt, n);
                    if new_phi > best_phi + 0.005 {
                        s_set.push(sw);
                        for &d in sp {
                            if s_mask[d as usize] == 0 {
                                s_mask[d as usize] = 1;
                                s_cnt += 1;
                                if t_mask[d as usize] != 0 {
                                    tp += 1;
                                }
                            }
                        }
                        best_phi = new_phi;
                    }
                }

                if best_phi >= 0.72 {
                    for &w in &t_set {
                        used_t.insert(w);
                    }
                    raw_poles.push(ParityPole {
                        src_words: s_set.into_iter().map(|s| s.to_string()).collect(),
                        tgt_words: t_set.into_iter().map(|s| s.to_string()).collect(),
                        phi: best_phi as f32,
                    });
                }
            }

            raw_poles.sort_by(|a, b| b.phi.partial_cmp(&a.phi).unwrap_or(std::cmp::Ordering::Equal));
            let mut used_s: AHashSet<String> = AHashSet::new();
            for pole in raw_poles {
                if pole.src_words.iter().any(|s| used_s.contains(s)) {
                    continue;
                }
                for s in &pole.src_words {
                    used_s.insert(s.clone());
                }
                poles.push(pole);
                if poles.len() >= 25 {
                    break;
                }
            }
        }

        // --- 2. Morphology-Safe SymSpell 1-Delete Typo Index ---
        let mut del_idx: AHashMap<String, Vec<(String, u32)>> = AHashMap::new();
        let mut vocab_sorted: Vec<(&str, u32)> = t_df
            .iter()
            .filter(|(w, &c)| c >= 5 && {
                let len = w.chars().count();
                (4..=24).contains(&len)
            })
            .map(|(w, &c)| (w.as_str(), c))
            .collect();
        vocab_sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

        for (w, df) in vocab_sorted {
            let chars: Vec<char> = w.chars().collect();
            for i in 0..chars.len() {
                let mut d = String::with_capacity(w.len());
                for (j, &c) in chars.iter().enumerate() {
                    if j != i {
                        d.push(c);
                    }
                }
                let entry = del_idx.entry(d).or_default();
                if entry.len() < 4 {
                    entry.push((w.to_string(), df));
                }
            }
        }

        Self {
            poles,
            t_df,
            s_df,
            t_char_cnt,
            t_char_tot,
            del_idx,
            q_phi,
            e_phi,
            quote_phi,
            term_punct_rate,
        }
    }

    pub fn score_pair(
        &self,
        src_text: &str,
        tgt_text: &str,
        sw: &[String],
        tw: &[String],
    ) -> ParitySurfaceScore {
        let s_set: AHashSet<&str> = sw.iter().map(|s| s.as_str()).collect();
        let t_set: AHashSet<&str> = tw.iter().map(|s| s.as_str()).collect();

        // 1. Allosteric Parity Switch Conservation
        let mut parity_pen = 0.0f64;
        let mut parity_breaks = Vec::new();
        for pole in &self.poles {
            let has_s = pole.src_words.iter().any(|w| s_set.contains(w.as_str()));
            let has_t = pole.tgt_words.iter().any(|w| t_set.contains(w.as_str()));
            if has_s != has_t {
                let p2 = (pole.phi as f64) * (pole.phi as f64);
                parity_pen += p2;
                let s_rep = pole.src_words.first().cloned().unwrap_or_default();
                let t_rep = pole.tgt_words.first().cloned().unwrap_or_default();
                parity_breaks.push((s_rep, t_rep, pole.phi));
            }
        }

        // 2. Morphology-Safe SymSpell 1-Delete Typo Likelihood Ratio
        let mut typo_score = 0.0f64;
        let mut worst_typo_token: Option<(usize, String, String)> = None;
        let mut checked_oov: AHashSet<&str> = AHashSet::new();

        for (idx, w) in tw.iter().enumerate() {
            if !checked_oov.insert(w.as_str()) {
                continue;
            }
            if self.t_df.contains_key(w.as_str()) || s_set.contains(w.as_str()) {
                continue;
            }
            let chars: Vec<char> = w.chars().collect();
            if !(4..=24).contains(&chars.len()) {
                continue;
            }

            let mut best_nbr_df = 0u32;
            let mut best_nbr_word: Option<&str> = None;

            for i in 0..chars.len() {
                let mut d = String::with_capacity(w.len());
                for (j, &c) in chars.iter().enumerate() {
                    if j != i {
                        d.push(c);
                    }
                }
                if let Some(&dir_df) = self.t_df.get(d.as_str()) {
                    if dir_df >= 5 && !is_affix_only_edit(w, &d) && dir_df > best_nbr_df {
                        best_nbr_df = dir_df;
                        // Look up actual string from del_idx or use d (we'll store owned below)
                        best_nbr_word = None;
                    }
                }
                if let Some(bucket) = self.del_idx.get(d.as_str()) {
                    for (cand, cdf) in bucket {
                        if cand != w && *cdf >= 5 && !is_affix_only_edit(w, cand) && *cdf > best_nbr_df {
                            best_nbr_df = *cdf;
                            best_nbr_word = Some(cand.as_str());
                        }
                    }
                }
            }
            if let Some(bucket) = self.del_idx.get(w.as_str()) {
                for (cand, cdf) in bucket {
                    if cand != w && *cdf >= 5 && !is_affix_only_edit(w, cand) && *cdf > best_nbr_df {
                        best_nbr_df = *cdf;
                        best_nbr_word = Some(cand.as_str());
                    }
                }
            }

            if best_nbr_df >= 5 {
                let sc = (best_nbr_df as f64 + 1.0).ln();
                if sc > typo_score {
                    typo_score = sc;
                    let sug = best_nbr_word.unwrap_or("").to_string();
                    worst_typo_token = Some((idx, w.clone(), sug));
                }
            }
        }

        // 3. Digit / Number Conservation
        let s_nums = extract_numbers(src_text);
        let t_nums = extract_numbers(tgt_text);
        let mut num_penalty = 0.0f64;
        if s_nums != t_nums {
            let mut sm: AHashMap<&str, i32> = AHashMap::new();
            for x in &s_nums {
                *sm.entry(x.as_str()).or_insert(0) += 1;
            }
            for x in &t_nums {
                *sm.entry(x.as_str()).or_insert(0) -= 1;
            }
            let diff: i32 = sm.values().map(|v| v.abs()).sum();
            num_penalty = (diff as f64 * 1.5).min(3.0);
        }

        // 4. Adaptive Punctuation Polarity Parity
        let mut punct_penalty = 0.0f64;
        if self.q_phi >= 0.65 && has_question(src_text) != has_question(tgt_text) {
            punct_penalty += (self.q_phi as f64) * (self.q_phi as f64);
        }
        if self.e_phi >= 0.65 && has_exclam(src_text) != has_exclam(tgt_text) {
            punct_penalty += (self.e_phi as f64) * (self.e_phi as f64);
        }

        // 5. Untranslated Source-Language Bleed (source-exclusive word leaked into target!)
        let mut bleed_penalty = 0.0f64;
        let mut worst_bleed_token: Option<String> = None;
        let mut worst_bleed_w = 0.0f64;
        for &w in &t_set {
            if w.chars().count() < 3 || w.chars().all(|c| c.is_numeric()) {
                continue;
            }
            let sd = self.s_df.get(w).copied().unwrap_or(0);
            if sd < 2 {
                continue;
            }
            let td = self.t_df.get(w).copied().unwrap_or(0);
            let w_pen = if s_set.contains(w) && td == 0 {
                2.0
            } else if sd >= 4 && td == 0 {
                1.2
            } else if s_set.contains(w) && sd >= 5 && (sd as f64 / (td as f64 + 1.0)) >= 8.0 {
                1.0
            } else {
                0.0
            };
            if w_pen > 0.0 {
                bleed_penalty += w_pen;
                if w_pen > worst_bleed_w {
                    worst_bleed_w = w_pen;
                    worst_bleed_token = Some(w.to_string());
                }
            }
        }
        bleed_penalty = bleed_penalty.min(4.5);

        // 6. Target Alphabet / Script Inventory Guard (characters unseen in project's checked targets)
        let mut foreign_char_penalty = 0.0f64;
        if self.t_char_tot >= 200 {
            let mut f_hits = 0.0f64;
            let mut n_nonws = 0usize;
            for ch in tgt_text.chars() {
                if ch.is_whitespace() {
                    continue;
                }
                n_nonws += 1;
                let cnt = self.t_char_cnt.get(&ch).copied().unwrap_or(0);
                if cnt == 0 {
                    f_hits += 1.0;
                } else if cnt <= 2 && (cnt as f64 / self.t_char_tot as f64) < 1e-4 {
                    f_hits += 0.35;
                }
            }
            if f_hits > 0.0 {
                let rate = f_hits / (n_nonws.max(6) as f64);
                foreign_char_penalty = (12.0 * rate).min(3.5);
            }
        }

        // 7. Delimiter / Quote Balance + Adaptive Quote Parity + Terminal Punctuation Skeleton
        let mut delim_penalty = 0.0f64;
        for &(op, cl) in &[('(', ')'), ('[', ']'), ('“', '”'), ('«', '»'), ('„', '“')] {
            let c1 = tgt_text.chars().filter(|&c| c == op).count();
            let c2 = tgt_text.chars().filter(|&c| c == cl).count();
            if c1 != c2 {
                delim_penalty += 1.0;
            }
        }
        let straight_q = tgt_text.chars().filter(|&c| c == '"').count();
        if straight_q % 2 == 1 {
            delim_penalty += 1.0;
        }
        if self.quote_phi >= 0.55 && has_quote(src_text) != has_quote(tgt_text) {
            delim_penalty += (self.quote_phi as f64) * 1.1;
        }
        if self.term_punct_rate >= 0.92 && has_terminal_punct(src_text) && !has_terminal_punct(tgt_text) {
            delim_penalty += 0.9;
        }
        delim_penalty = delim_penalty.min(3.0);

        ParitySurfaceScore {
            parity_score: -parity_pen,
            surface_score: -(0.75 * typo_score
                + 1.2 * num_penalty
                + 1.1 * punct_penalty
                + 0.95 * bleed_penalty
                + 0.90 * foreign_char_penalty
                + 0.65 * delim_penalty),
            typo_score,
            num_penalty,
            punct_penalty,
            bleed_penalty,
            foreign_char_penalty,
            delim_penalty,
            worst_typo_token,
            worst_bleed_token,
            parity_breaks,
        }
    }
}

use ahash::AHashMap;
use unicode_general_category::{get_general_category, GeneralCategory};

fn is_punct(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::ConnectorPunctuation
            | GeneralCategory::DashPunctuation
            | GeneralCategory::OpenPunctuation
            | GeneralCategory::ClosePunctuation
            | GeneralCategory::InitialPunctuation
            | GeneralCategory::FinalPunctuation
            | GeneralCategory::OtherPunctuation
    )
}

/// Separate punctuation tokens similarly to sacrebleu's chrF++ word tokenizer.
fn chrf_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else if is_punct(ch) {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            out.push(ch.to_string());
        } else {
            cur.push(ch);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// Pure-Rust sentence-level chrF++ (`char_order = 6`, `word_order = 2`, `beta = 2.0`), returns 0.0..=100.0.
pub fn chrf_pp(hyp: &str, reference: &str) -> f64 {
    if hyp.trim().is_empty() || reference.trim().is_empty() {
        return 0.0;
    }
    let hyp_chars: Vec<char> = hyp.chars().filter(|c| !c.is_whitespace()).collect();
    let ref_chars: Vec<char> = reference.chars().filter(|c| !c.is_whitespace()).collect();

    let mut total_prec = 0.0f64;
    let mut total_rec = 0.0f64;
    let mut n_orders = 0usize;

    // Character n-grams 1..=6
    for n in 1..=6usize {
        if hyp_chars.len() < n && ref_chars.len() < n {
            continue;
        }
        n_orders += 1;
        if hyp_chars.len() < n || ref_chars.len() < n {
            continue;
        }
        let mut h_map: AHashMap<&[char], u32> = AHashMap::new();
        for w in hyp_chars.windows(n) {
            *h_map.entry(w).or_insert(0) += 1;
        }
        let mut r_map: AHashMap<&[char], u32> = AHashMap::new();
        for w in ref_chars.windows(n) {
            *r_map.entry(w).or_insert(0) += 1;
        }
        let mut matches = 0u32;
        for (k, &hc) in &h_map {
            if let Some(&rc) = r_map.get(k) {
                matches += hc.min(rc);
            }
        }
        let h_tot = (hyp_chars.len() - n + 1) as f64;
        let r_tot = (ref_chars.len() - n + 1) as f64;
        total_prec += matches as f64 / h_tot;
        total_rec += matches as f64 / r_tot;
    }

    // Word n-grams 1..=2
    let hyp_words = chrf_words(hyp);
    let ref_words = chrf_words(reference);
    for n in 1..=2usize {
        if hyp_words.len() < n && ref_words.len() < n {
            continue;
        }
        n_orders += 1;
        if hyp_words.len() < n || ref_words.len() < n {
            continue;
        }
        let mut h_map: AHashMap<&[String], u32> = AHashMap::new();
        for w in hyp_words.windows(n) {
            *h_map.entry(w).or_insert(0) += 1;
        }
        let mut r_map: AHashMap<&[String], u32> = AHashMap::new();
        for w in ref_words.windows(n) {
            *r_map.entry(w).or_insert(0) += 1;
        }
        let mut matches = 0u32;
        for (k, &hc) in &h_map {
            if let Some(&rc) = r_map.get(k) {
                matches += hc.min(rc);
            }
        }
        let h_tot = (hyp_words.len() - n + 1) as f64;
        let r_tot = (ref_words.len() - n + 1) as f64;
        total_prec += matches as f64 / h_tot;
        total_rec += matches as f64 / r_tot;
    }

    if n_orders == 0 {
        return 0.0;
    }
    let avg_p = total_prec / n_orders as f64;
    let avg_r = total_rec / n_orders as f64;
    let beta_sq = 4.0f64; // beta = 2.0
    let denom = beta_sq * avg_p + avg_r;
    if denom <= 1e-12 {
        0.0
    } else {
        100.0 * (1.0 + beta_sq) * avg_p * avg_r / denom
    }
}

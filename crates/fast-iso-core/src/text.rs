use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

#[inline]
pub fn is_word_char(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
            | GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
            | GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

#[inline]
pub fn is_mark_char(ch: char) -> bool {
    matches!(
        get_general_category(ch),
        GeneralCategory::NonspacingMark
            | GeneralCategory::SpacingMark
            | GeneralCategory::EnclosingMark
    )
}

/// Python-compatible casefold for common Unicode scripts (`to_lowercase` plus German sharp-s).
pub fn casefold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            'ß' | 'ẞ' => out.push_str("ss"),
            'ς' => out.push('σ'),
            _ => {
                for lc in ch.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    out
}

/// Universal script-safe tokenizer: NFKC -> casefold, keeping letters, combining marks, and numbers inside words.
/// Preserves Arabic/Syriac/Indic combining vowel marks (Mn/Mc) inside words.
pub fn tokenize(text: &str) -> Vec<String> {
    let norm: String = text.nfkc().collect();
    let folded = casefold(&norm);
    let mut toks = Vec::new();
    let mut cur = String::new();
    for ch in folded.chars() {
        if is_word_char(ch) {
            cur.push(ch);
        } else if !cur.is_empty() {
            toks.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    toks
}

/// Lossless surface splitter returning `(tokens, seps)` where `seps.len() == tokens.len() + 1`
/// and interleaving `seps[i] + tokens[i] ... + seps[n]` reconstructs `nfkc(text)`.
pub fn split_surface_spans(text: &str) -> (Vec<String>, Vec<String>) {
    let norm: String = text.nfkc().collect();
    let mut tokens = Vec::new();
    let mut seps = Vec::new();
    let mut cur_tok = String::new();
    let mut cur_sep = String::new();
    let mut in_tok = false;

    for ch in norm.chars() {
        if is_word_char(ch) {
            if !in_tok {
                seps.push(std::mem::take(&mut cur_sep));
                in_tok = true;
            }
            cur_tok.push(ch);
        } else {
            if in_tok {
                tokens.push(std::mem::take(&mut cur_tok));
                in_tok = false;
            }
            cur_sep.push(ch);
        }
    }
    if in_tok {
        tokens.push(cur_tok);
        seps.push(String::new());
    } else {
        seps.push(cur_sep);
    }
    (tokens, seps)
}

pub fn reconstruct_spans(tokens: &[String], seps: &[String]) -> String {
    let mut out = String::new();
    for (i, tok) in tokens.iter().enumerate() {
        if let Some(sep) = seps.get(i) {
            out.push_str(sep);
        }
        out.push_str(tok);
    }
    if let Some(last) = seps.last() {
        out.push_str(last);
    }
    out
}

/// Strip combining diacritics (Mn/Mc/Me) to expose consonantal skeletons in Abjad/Abugida scripts.
pub fn strip_marks(word: &str) -> String {
    let stripped: String = word.nfd().filter(|&ch| !is_mark_char(ch)).collect();
    stripped.nfc().collect()
}

/// Return augmented morphological/consonantal-skeleton views for a token list.
pub fn morph_views(toks: &[String]) -> Vec<String> {
    let mut aug = Vec::with_capacity(toks.len() * 3);
    for w in toks {
        aug.push(w.clone());
        let sk = strip_marks(w);
        let sk_len = sk.chars().count();
        if !sk.is_empty() && sk != *w && sk_len >= 2 {
            let mut k = String::with_capacity(2 + sk.len());
            k.push_str("k:");
            k.push_str(&sk);
            aug.push(k);
        }
        let base = if sk_len >= 4 { sk.as_str() } else { w.as_str() };
        let base_chars: Vec<char> = base.chars().collect();
        if base_chars.len() >= 5 {
            let mut p = String::with_capacity(18);
            p.push_str("p:");
            for &c in &base_chars[..4] {
                p.push(c);
            }
            aug.push(p);

            let mut s = String::with_capacity(18);
            s.push_str("s:");
            for &c in &base_chars[base_chars.len() - 4..] {
                s.push(c);
            }
            aug.push(s);
        }
    }
    aug
}

/// Unique elements preserving first-seen order.
pub fn unique_ordered(toks: &[String]) -> Vec<String> {
    let mut seen = ahash::AHashSet::with_capacity(toks.len());
    let mut out = Vec::with_capacity(toks.len());
    for t in toks {
        if seen.insert(t.as_str()) {
            out.push(t.clone());
        }
    }
    out
}

/// Repetition statistics `(uni_rep_diff, bi_rep_diff, loop_hits)` matching Python `_repetition_stats`.
pub fn repetition_stats(src_toks: &[String], tgt_toks: &[String]) -> (f64, f64, f64) {
    let n_t = tgt_toks.len();
    if n_t < 4 {
        return (0.0, 0.0, 0.0);
    }
    let t_uniq: ahash::AHashSet<&str> = tgt_toks.iter().map(|s| s.as_str()).collect();
    let s_uniq: ahash::AHashSet<&str> = src_toks.iter().map(|s| s.as_str()).collect();
    let t_rep = 1.0 - (t_uniq.len() as f64 / n_t as f64);
    let s_rep = 1.0 - (s_uniq.len() as f64 / (src_toks.len().max(1) as f64));

    let t_bi_len = n_t - 1;
    let mut t_bi_set = ahash::AHashSet::with_capacity(t_bi_len);
    for w in tgt_toks.windows(2) {
        t_bi_set.insert((w[0].as_str(), w[1].as_str()));
    }
    let t_bi_rep = 1.0 - (t_bi_set.len() as f64 / (t_bi_len.max(1) as f64));

    let s_bi_len = src_toks.len().saturating_sub(1);
    let mut s_bi_set = ahash::AHashSet::with_capacity(s_bi_len);
    for w in src_toks.windows(2) {
        s_bi_set.insert((w[0].as_str(), w[1].as_str()));
    }
    let s_bi_rep = 1.0 - (s_bi_set.len() as f64 / (s_bi_len.max(1) as f64));

    let mut loop_hits = 0.0;
    if n_t >= 6 {
        let mut tri_c: ahash::AHashMap<(&str, &str, &str), usize> = ahash::AHashMap::new();
        let n_tri = n_t - 2;
        for w in tgt_toks.windows(3) {
            *tri_c.entry((w[0].as_str(), w[1].as_str(), w[2].as_str())).or_insert(0) += 1;
        }
        let s_tri_max = if src_toks.len() >= 3 {
            let mut s_tri_c: ahash::AHashMap<(&str, &str, &str), usize> = ahash::AHashMap::new();
            for w in src_toks.windows(3) {
                *s_tri_c.entry((w[0].as_str(), w[1].as_str(), w[2].as_str())).or_insert(0) += 1;
            }
            s_tri_c.values().copied().max().unwrap_or(1)
        } else {
            1
        };
        let cap = s_tri_max.max(1);
        let extra_tri: usize = tri_c.values().map(|&c| c.saturating_sub(cap)).sum();
        loop_hits = extra_tri as f64 / (n_tri.max(1) as f64);
    }

    (t_rep - s_rep, t_bi_rep - s_bi_rep, loop_hits)
}

/// Split text by whitespace into two halves matching Python `_split_halves`.
pub fn split_halves(text: &str) -> (String, String) {
    let toks: Vec<&str> = text.split_whitespace().collect();
    if toks.len() < 4 {
        return (text.to_string(), text.to_string());
    }
    let mid = toks.len() / 2;
    (toks[..mid].join(" "), toks[mid..].join(" "))
}

/// Compact diacritic-stripped 4-char prefix or consonantal-skeleton key for OOV stem fallback.
pub fn stem_key(word: &str) -> String {
    let sk = strip_marks(word);
    let base = if sk.chars().count() >= 4 { sk.as_str() } else { word };
    let chars: Vec<char> = base.chars().collect();
    if chars.len() >= 5 {
        let mut out = String::with_capacity(18);
        out.push_str("p:");
        for &c in &chars[..4] {
            out.push(c);
        }
        out
    } else {
        let mut out = String::with_capacity(2 + sk.len());
        out.push_str("k:");
        out.push_str(&sk);
        out
    }
}

/// Map common Unicode decimal digits (ASCII, Arabic-Indic, Extended Arabic-Indic, Devanagari, Bengali, etc.) to '0'..'9'.
#[inline]
fn normalize_decimal_digit(ch: char) -> Option<char> {
    if ch.is_ascii_digit() {
        return Some(ch);
    }
    if get_general_category(ch) != GeneralCategory::DecimalNumber {
        return None;
    }
    let cp = ch as u32;
    // Standard Unicode Nd blocks are contiguous 10-codepoint ranges 0..=9
    const BASES: &[u32] = &[
        0x0660, // Arabic-Indic
        0x06F0, // Extended Arabic-Indic
        0x0966, // Devanagari
        0x09E6, // Bengali
        0x0A66, // Gurmukhi
        0x0AE6, // Gujarati
        0x0B66, // Oriya
        0x0BE6, // Tamil
        0x0C66, // Telugu
        0x0CE6, // Kannada
        0x0D66, // Malayalam
        0x0E50, // Thai
        0x0ED0, // Lao
        0x0F20, // Tibetan
        0x1040, // Myanmar
        0x17E0, // Khmer
    ];
    for &base in BASES {
        if cp >= base && cp < base + 10 {
            return char::from_u32('0' as u32 + (cp - base));
        }
    }
    Some(ch)
}

/// Extract sorted, script-normalized decimal number tokens (e.g. "12", "١٢" -> "12").
pub fn extract_numbers(text: &str) -> Vec<String> {
    let mut nums = Vec::new();
    let mut cur = String::new();
    for ch in text.nfkc() {
        if let Some(d) = normalize_decimal_digit(ch) {
            cur.push(d);
        } else if !cur.is_empty() {
            // Trim leading zeros unless "0"
            let trimmed = cur.trim_start_matches('0');
            nums.push(if trimmed.is_empty() { "0".to_string() } else { trimmed.to_string() });
            cur.clear();
        }
    }
    if !cur.is_empty() {
        let trimmed = cur.trim_start_matches('0');
        nums.push(if trimmed.is_empty() { "0".to_string() } else { trimmed.to_string() });
    }
    nums.sort_unstable();
    nums
}

/// Detect interrogative punctuation across scripts (?, ؟, ¿, or Greek/Armenian trailing ; / ;).
pub fn has_question(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.chars().any(|c| matches!(c, '?' | '؟' | '¿' | '՞' | ';')) {
        return true;
    }
    // Greek question mark is often encoded as ASCII ';' at the end of a clause/sentence
    if trimmed.ends_with(';') || trimmed.ends_with('؛') {
        // Only treat trailing ';' as question if text contains Greek script chars
        return trimmed.chars().any(|c| ('\u{0370}'..='\u{03FF}').contains(&c) || ('\u{1F00}'..='\u{1FFF}').contains(&c));
    }
    false
}

/// Detect exclamatory punctuation across scripts (!, ¡).
pub fn has_exclam(text: &str) -> bool {
    text.chars().any(|c| matches!(c, '!' | '¡' | '՜'))
}

/// True if two words differ ONLY by a single-character prefix or suffix (valid inflection/morphology, not an internal typo).
pub fn is_affix_only_edit(a: &str, b: &str) -> bool {
    let la = a.chars().count();
    let lb = b.chars().count();
    if la.abs_diff(lb) != 1 {
        return false;
    }
    let (sh, lg) = if la < lb { (a, b) } else { (b, a) };
    lg.starts_with(sh) || lg.ends_with(sh)
}

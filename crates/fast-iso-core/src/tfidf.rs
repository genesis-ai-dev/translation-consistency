use ahash::AHashMap;
use serde::{Deserialize, Serialize};

use crate::text::tokenize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Analyzer {
    CharWb35,
    Word,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SparseRow {
    pub indices: Vec<u32>,
    pub values: Vec<f32>,
}

/// Exact sklearn-compatible TfidfVectorizer + CSR matrix (with transient CSC inverted index for O(nnz(q)) dot products).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TfidfMatrix {
    pub analyzer: Analyzer,
    pub n_rows: usize,
    pub vocab: AHashMap<String, u32>,
    pub idf: Vec<f32>,
    /// CSR representation (each row's `col_idx` slice is strictly sorted ascending)
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub values: Vec<f32>,
    /// Rebuilt lazily/on-load; skipped in serialization to halve blob size.
    #[serde(skip)]
    csc_ptr: Vec<u32>,
    #[serde(skip)]
    csc_row: Vec<u32>,
    #[serde(skip)]
    csc_val: Vec<f32>,
}

/// Extract sklearn-identical `char_wb` (3..=5) n-grams from lowercased text.
pub fn extract_char_wb_ngrams(text: &str, min_n: usize, max_n: usize) -> Vec<String> {
    let lower = text.to_lowercase();
    let mut out = Vec::new();
    for w in lower.split_whitespace() {
        let mut chars: Vec<char> = Vec::with_capacity(w.chars().count() + 2);
        chars.push(' ');
        chars.extend(w.chars());
        chars.push(' ');
        let w_len = chars.len();
        for n in min_n..=max_n {
            let mut offset = 0usize;
            let end = n.min(w_len);
            out.push(chars[0..end].iter().collect());
            while offset + n < w_len {
                offset += 1;
                out.push(chars[offset..offset + n].iter().collect());
            }
            if offset == 0 {
                break;
            }
        }
    }
    out
}

impl TfidfMatrix {
    pub fn fit(
        texts: &[String],
        analyzer: Analyzer,
        min_df: usize,
        max_features: usize,
    ) -> Self {
        let n_rows = texts.len();
        let mut doc_terms: Vec<AHashMap<String, u32>> = Vec::with_capacity(n_rows);
        let mut df_map: AHashMap<String, usize> = AHashMap::new();
        let mut tf_total: AHashMap<String, usize> = AHashMap::new();

        for text in texts {
            let terms = match analyzer {
                Analyzer::CharWb35 => extract_char_wb_ngrams(text, 3, 5),
                Analyzer::Word => tokenize(text),
            };
            let mut counts: AHashMap<String, u32> = AHashMap::new();
            for t in terms {
                *counts.entry(t).or_insert(0) += 1;
            }
            for (term, &cnt) in &counts {
                *df_map.entry(term.clone()).or_insert(0) += 1;
                *tf_total.entry(term.clone()).or_insert(0) += cnt as usize;
            }
            doc_terms.push(counts);
        }

        // Filter by min_df
        let mut kept: Vec<(String, usize, usize)> = df_map
            .into_iter()
            .filter(|(_, df)| *df >= min_df)
            .map(|(term, df)| {
                let tot = tf_total.get(&term).copied().unwrap_or(0);
                (term, df, tot)
            })
            .collect();

        // If exceeding max_features, keep top by total term frequency (tie-break alphabetically, matching sklearn)
        if kept.len() > max_features {
            kept.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            kept.truncate(max_features);
        }
        // Sort vocabulary alphabetically (matching sklearn)
        kept.sort_by(|a, b| a.0.cmp(&b.0));

        let n_vocab = kept.len();
        let mut vocab: AHashMap<String, u32> = AHashMap::with_capacity(n_vocab);
        let mut idf: Vec<f32> = Vec::with_capacity(n_vocab);
        let n_docs_f = n_rows as f64;
        for (i, (term, df, _)) in kept.into_iter().enumerate() {
            vocab.insert(term, i as u32);
            // sklearn smooth_idf=True: log((1 + n) / (1 + df)) + 1.0
            let val = (((1.0 + n_docs_f) / (1.0 + df as f64)).ln() + 1.0) as f32;
            idf.push(val);
        }

        let mut row_ptr = Vec::with_capacity(n_rows + 1);
        let mut col_idx = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0u32);

        let mut row_entries: Vec<(u32, f32)> = Vec::new();
        for counts in &doc_terms {
            row_entries.clear();
            let mut norm_sq = 0.0f64;
            for (term, &cnt) in counts {
                if let Some(&cid) = vocab.get(term) {
                    // sublinear_tf=True: 1 + ln(tf)
                    let tf = 1.0 + (cnt as f64).ln();
                    let w = (tf * idf[cid as usize] as f64) as f32;
                    norm_sq += (w as f64) * (w as f64);
                    row_entries.push((cid, w));
                }
            }
            row_entries.sort_unstable_by_key(|&(cid, _)| cid);
            let inv_norm = if norm_sq > 0.0 {
                (1.0 / norm_sq.sqrt()) as f32
            } else {
                0.0
            };
            for &(cid, w) in &row_entries {
                col_idx.push(cid);
                values.push(w * inv_norm);
            }
            row_ptr.push(col_idx.len() as u32);
        }

        let mut mat = Self {
            analyzer,
            n_rows,
            vocab,
            idf,
            row_ptr,
            col_idx,
            values,
            csc_ptr: Vec::new(),
            csc_row: Vec::new(),
            csc_val: Vec::new(),
        };
        mat.rebuild_csc();
        mat
    }

    pub fn rebuild_csc(&mut self) {
        let n_cols = self.idf.len();
        let mut counts = vec![0u32; n_cols];
        for &c in &self.col_idx {
            counts[c as usize] += 1;
        }
        let mut ptr = Vec::with_capacity(n_cols + 1);
        let mut acc = 0u32;
        for &c in &counts {
            ptr.push(acc);
            acc += c;
        }
        ptr.push(acc);

        let nnz = self.col_idx.len();
        let mut csc_row = vec![0u32; nnz];
        let mut csc_val = vec![0.0f32; nnz];
        let mut cursor = ptr[..n_cols].to_vec();

        for r in 0..self.n_rows {
            let start = self.row_ptr[r] as usize;
            let end = self.row_ptr[r + 1] as usize;
            for idx in start..end {
                let c = self.col_idx[idx] as usize;
                let pos = cursor[c] as usize;
                csc_row[pos] = r as u32;
                csc_val[pos] = self.values[idx];
                cursor[c] += 1;
            }
        }
        self.csc_ptr = ptr;
        self.csc_row = csc_row;
        self.csc_val = csc_val;
    }

    pub fn transform_one(&self, text: &str) -> SparseRow {
        let terms = match self.analyzer {
            Analyzer::CharWb35 => extract_char_wb_ngrams(text, 3, 5),
            Analyzer::Word => tokenize(text),
        };
        let mut counts: AHashMap<u32, u32> = AHashMap::new();
        for t in terms {
            if let Some(&cid) = self.vocab.get(&t) {
                *counts.entry(cid).or_insert(0) += 1;
            }
        }
        let mut entries: Vec<(u32, f32)> = Vec::with_capacity(counts.len());
        let mut norm_sq = 0.0f64;
        for (cid, cnt) in counts {
            let tf = 1.0 + (cnt as f64).ln();
            let w = (tf * self.idf[cid as usize] as f64) as f32;
            norm_sq += (w as f64) * (w as f64);
            entries.push((cid, w));
        }
        entries.sort_unstable_by_key(|&(cid, _)| cid);
        let inv_norm = if norm_sq > 0.0 {
            (1.0 / norm_sq.sqrt()) as f32
        } else {
            0.0
        };
        let mut indices = Vec::with_capacity(entries.len());
        let mut values = Vec::with_capacity(entries.len());
        for (cid, w) in entries {
            indices.push(cid);
            values.push(w * inv_norm);
        }
        SparseRow { indices, values }
    }

    /// Compute cosine similarity between `q` and every row of `self` using CSC inverted postings.
    pub fn dot_all(&self, q: &SparseRow) -> Vec<f64> {
        let mut out = vec![0.0f64; self.n_rows];
        if self.csc_ptr.len() == self.idf.len() + 1 {
            for (&cid, &qv) in q.indices.iter().zip(q.values.iter()) {
                let c = cid as usize;
                let start = self.csc_ptr[c] as usize;
                let end = self.csc_ptr[c + 1] as usize;
                let qf = qv as f64;
                for idx in start..end {
                    out[self.csc_row[idx] as usize] += qf * (self.csc_val[idx] as f64);
                }
            }
        } else {
            for r in 0..self.n_rows {
                out[r] = self.dot_row(q, r);
            }
        }
        out
    }

    /// Compute cosine similarity between `q` and a single CSR row `row_idx` via sorted merge-join.
    #[inline]
    pub fn dot_row(&self, q: &SparseRow, row_idx: usize) -> f64 {
        let start = self.row_ptr[row_idx] as usize;
        let end = self.row_ptr[row_idx + 1] as usize;
        let r_cols = &self.col_idx[start..end];
        let r_vals = &self.values[start..end];
        let q_cols = &q.indices;
        let q_vals = &q.values;
        let mut i = 0usize;
        let mut j = 0usize;
        let mut sum = 0.0f64;
        while i < r_cols.len() && j < q_cols.len() {
            let rc = r_cols[i];
            let qc = q_cols[j];
            if rc == qc {
                sum += (r_vals[i] as f64) * (q_vals[j] as f64);
                i += 1;
                j += 1;
            } else if rc < qc {
                i += 1;
            } else {
                j += 1;
            }
        }
        sum
    }

    /// Compute cosine similarity between two `SparseRow`s.
    #[inline]
    pub fn dot_sparse(a: &SparseRow, b: &SparseRow) -> f64 {
        let mut i = 0usize;
        let mut j = 0usize;
        let mut sum = 0.0f64;
        while i < a.indices.len() && j < b.indices.len() {
            let ac = a.indices[i];
            let bc = b.indices[j];
            if ac == bc {
                sum += (a.values[i] as f64) * (b.values[j] as f64);
                i += 1;
                j += 1;
            } else if ac < bc {
                i += 1;
            } else {
                j += 1;
            }
        }
        sum
    }

    /// Compute cosine similarity between `q` and a subset of row indices.
    pub fn dot_rows(&self, q: &SparseRow, rows: &[usize]) -> Vec<f64> {
        rows.iter().map(|&r| self.dot_row(q, r)).collect()
    }

    /// Subword/feature-universal TF-IDF-weighted fraction of query `q`'s features
    /// covered by the union of indexed rows `doc_ids`. Strictly in-language and O(|q| * |doc_ids| * log(row_len)).
    pub fn union_coverage(&self, q: &SparseRow, doc_ids: &[usize]) -> f64 {
        if q.indices.is_empty() || doc_ids.is_empty() {
            return 0.0;
        }
        let mut cov_w = 0.0f64;
        let mut tot_w = 0.0f64;
        for (&feat, &val) in q.indices.iter().zip(q.values.iter()) {
            let w = (val as f64).abs();
            tot_w += w;
            let mut hit = false;
            for &r in doc_ids {
                if r >= self.n_rows {
                    continue;
                }
                let start = self.row_ptr[r] as usize;
                let end = self.row_ptr[r + 1] as usize;
                if self.col_idx[start..end].binary_search(&feat).is_ok() {
                    hit = true;
                    break;
                }
            }
            if hit {
                cov_w += w;
            }
        }
        if tot_w > 1e-12 { cov_w / tot_w } else { 0.0 }
    }
}

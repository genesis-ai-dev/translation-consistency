use fast_iso_core::{
    chrf_pp as core_chrf_pp, FastIso, FitOptions, GlossaryOptions, ParallelPair, PickBestOptions,
    LATEST_VERSION, SUPPORTED_VERSIONS,
};
use serde::Deserialize;
use wasm_bindgen::prelude::*;

fn to_js_err(msg: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&msg.to_string())
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsFitOptions {
    version: Option<String>,
    fit_cal: Option<bool>,
    max_cal: Option<usize>,
    index_cap: Option<usize>,
    disable_index_cap: Option<bool>,
    max_lexical_pairs: Option<usize>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsPickBestOptions {
    iso_weight: Option<f64>,
    stitch: Option<bool>,
    glossary_swap: Option<bool>,
    max_edits: Option<usize>,
    min_support: Option<usize>,
}

#[derive(Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct JsGlossaryOptions {
    max_terms: Option<usize>,
    min_df: Option<u32>,
    min_prob: Option<f64>,
    passage_locks: Option<std::collections::HashMap<String, String>>,
}

#[wasm_bindgen(js_name = latestVersion)]
pub fn latest_version() -> String {
    LATEST_VERSION.to_string()
}

#[wasm_bindgen(js_name = supportedVersions)]
pub fn supported_versions() -> JsValue {
    serde_wasm_bindgen::to_value(SUPPORTED_VERSIONS).unwrap_or(JsValue::NULL)
}

#[wasm_bindgen(js_name = chrfPP)]
pub fn chrf_pp(hyp: &str, reference: &str) -> f64 {
    core_chrf_pp(hyp, reference)
}

#[wasm_bindgen(js_name = peekSerializedVersion)]
pub fn peek_serialized_version(bytes: &[u8]) -> Result<String, JsValue> {
    FastIso::peek_serialized_version(bytes).map_err(to_js_err)
}

#[wasm_bindgen]
pub struct WasmFastIso {
    inner: FastIso,
}

#[wasm_bindgen]
impl WasmFastIso {
    #[wasm_bindgen(constructor)]
    pub fn fit(pairs_js: JsValue, options_js: JsValue) -> Result<WasmFastIso, JsValue> {
        let pairs: Vec<ParallelPair> = serde_wasm_bindgen::from_value(pairs_js).map_err(to_js_err)?;
        let js_opts: JsFitOptions = if options_js.is_undefined() || options_js.is_null() {
            JsFitOptions::default()
        } else {
            serde_wasm_bindgen::from_value(options_js).map_err(to_js_err)?
        };

        let def = FitOptions::default();
        let index_cap = if js_opts.disable_index_cap.unwrap_or(false) {
            None
        } else {
            js_opts.index_cap.or(def.index_cap)
        };
        let opts = FitOptions {
            version: js_opts.version.unwrap_or(def.version),
            fit_cal: js_opts.fit_cal.unwrap_or(def.fit_cal),
            max_cal: js_opts.max_cal.unwrap_or(def.max_cal),
            index_cap,
            max_lexical_pairs: js_opts.max_lexical_pairs.unwrap_or(def.max_lexical_pairs),
        };

        let inner = FastIso::fit(&pairs, &opts).map_err(to_js_err)?;
        Ok(WasmFastIso { inner })
    }

    #[wasm_bindgen(js_name = deserialize)]
    pub fn deserialize(bytes: &[u8], version: Option<String>) -> Result<WasmFastIso, JsValue> {
        let ver = version.as_deref().unwrap_or("latest");
        let inner = FastIso::deserialize(bytes, ver).map_err(to_js_err)?;
        Ok(WasmFastIso { inner })
    }

    #[wasm_bindgen(getter, js_name = engineVersion)]
    pub fn engine_version(&self) -> String {
        self.inner.engine_version().to_string()
    }

    #[wasm_bindgen(getter, js_name = corpusSize)]
    pub fn corpus_size(&self) -> usize {
        self.inner.n_corpus()
    }

    #[wasm_bindgen(getter, js_name = lexicalSize)]
    pub fn lexical_size(&self) -> usize {
        self.inner.n_lexical()
    }

    #[wasm_bindgen(js_name = serialize)]
    pub fn serialize(&self) -> Result<Vec<u8>, JsValue> {
        self.inner.serialize().map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = scoreBatch)]
    pub fn score_batch(&self, source: &str, candidates_js: JsValue) -> Result<JsValue, JsValue> {
        let cands: Vec<String> = serde_wasm_bindgen::from_value(candidates_js).map_err(to_js_err)?;
        let refs: Vec<&str> = cands.iter().map(|s| s.as_str()).collect();
        let out = self.inner.score_batch(source, &refs);
        serde_wasm_bindgen::to_value(&out).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = pickBest)]
    pub fn pick_best(
        &self,
        source: &str,
        candidates_js: JsValue,
        options_js: JsValue,
    ) -> Result<JsValue, JsValue> {
        let cands: Vec<String> = serde_wasm_bindgen::from_value(candidates_js).map_err(to_js_err)?;
        let js_opts: JsPickBestOptions = if options_js.is_undefined() || options_js.is_null() {
            JsPickBestOptions::default()
        } else {
            serde_wasm_bindgen::from_value(options_js).map_err(to_js_err)?
        };
        let def = PickBestOptions::default();
        let opts = PickBestOptions {
            iso_weight: js_opts.iso_weight.unwrap_or(def.iso_weight),
            stitch: js_opts.stitch.unwrap_or(def.stitch),
            glossary_swap: js_opts.glossary_swap.unwrap_or(def.glossary_swap),
            max_edits: js_opts.max_edits.unwrap_or(def.max_edits),
            min_support: js_opts.min_support.unwrap_or(def.min_support),
        };
        let refs: Vec<&str> = cands.iter().map(|s| s.as_str()).collect();
        let out = self.inner.pick_best(source, &refs, &opts);
        serde_wasm_bindgen::to_value(&out).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = extractGlossary)]
    pub fn extract_glossary(&self, source: &str, options_js: JsValue) -> Result<JsValue, JsValue> {
        let js_opts: JsGlossaryOptions = if options_js.is_undefined() || options_js.is_null() {
            JsGlossaryOptions::default()
        } else {
            serde_wasm_bindgen::from_value(options_js).map_err(to_js_err)?
        };
        let def = GlossaryOptions::default();
        let opts = GlossaryOptions {
            max_terms: js_opts.max_terms.unwrap_or(def.max_terms),
            min_df: js_opts.min_df.unwrap_or(def.min_df),
            min_prob: js_opts.min_prob.unwrap_or(def.min_prob),
            passage_locks: js_opts
                .passage_locks
                .map(|m| m.into_iter().collect())
                .unwrap_or_default(),
        };
        let out = self.inner.extract_glossary(source, &opts);
        serde_wasm_bindgen::to_value(&out).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = localizeSpans)]
    pub fn localize_spans(
        &self,
        source: &str,
        candidate: &str,
        max_window: Option<usize>,
    ) -> Result<JsValue, JsValue> {
        let out = self
            .inner
            .localize_spans(source, candidate, max_window.unwrap_or(2));
        serde_wasm_bindgen::to_value(&out).map_err(to_js_err)
    }

    #[wasm_bindgen(js_name = scanPassageDrift)]
    pub fn scan_passage_drift(
        &self,
        sources_js: JsValue,
        targets_js: JsValue,
    ) -> Result<JsValue, JsValue> {
        let sources: Vec<String> = serde_wasm_bindgen::from_value(sources_js).map_err(to_js_err)?;
        let targets: Vec<String> = serde_wasm_bindgen::from_value(targets_js).map_err(to_js_err)?;
        let s_refs: Vec<&str> = sources.iter().map(|s| s.as_str()).collect();
        let t_refs: Vec<&str> = targets.iter().map(|s| s.as_str()).collect();
        let out = self.inner.scan_passage_drift(&s_refs, &t_refs);
        serde_wasm_bindgen::to_value(&out).map_err(to_js_err)
    }
}

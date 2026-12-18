use crate::encoder::model::Encoder;

pub const DEFAULT_MAX_QUERY_CHARS: usize = 1000;

/// Prepares a raw user query and embeds it with the shared `Encoder`.
pub struct QueryEncoder {
    max_chars: usize,
    prefix: String,
}

impl Default for QueryEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl QueryEncoder {
    pub fn new() -> Self {
        Self {
            max_chars: DEFAULT_MAX_QUERY_CHARS,
            prefix: String::new(),
        }
    }

    pub fn with_max_chars(mut self, max_chars: usize) -> Self {
        assert!(max_chars > 0);
        self.max_chars = max_chars;
        self
    }

    /// For models that expect a prefix, e.g. "query: " for e5/bge.
    pub fn with_prefix(mut self, prefix: &str) -> Self {
        self.prefix = prefix.to_string();
        self
    }

    /// Clean the raw query: collapse whitespace, reject empty, truncate on a
    /// char boundary, then add the model prefix.
    pub fn prepare(&self, query: &str) -> anyhow::Result<String> {
        let cleaned = query.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.is_empty() {
            anyhow::bail!("query is empty");
        }
        let cut = match cleaned.char_indices().nth(self.max_chars) {
            Some((i, _)) => cleaned[..i].trim_end(),
            None => cleaned.as_str(),
        };
        Ok(format!("{}{}", self.prefix, cut))
    }

    /// Step 1: raw query -> normalized query vector.
    pub fn encode(&self, enc: &mut Encoder, query: &str) -> anyhow::Result<Vec<f32>> {
        let prepared = self.prepare(query)?;
        enc.embed_query(&prepared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::model::test_support::{dot, shared};

    // ---- prepare(): no model needed, fast ----

    #[test]
    fn trims_and_collapses_whitespace() {
        let qe = QueryEncoder::new();
        assert_eq!(
            qe.prepare("  what   is\n\tRAG ?  ").unwrap(),
            "what is RAG ?"
        );
    }

    #[test]
    fn short_query_unchanged() {
        let qe = QueryEncoder::new();
        assert_eq!(
            qe.prepare("capital of France").unwrap(),
            "capital of France"
        );
    }

    #[test]
    fn empty_query_errors() {
        let qe = QueryEncoder::new();
        assert!(qe.prepare("").is_err());
    }

    #[test]
    fn whitespace_only_query_errors() {
        let qe = QueryEncoder::new();
        assert!(qe.prepare(" \n\t  ").is_err());
    }

    #[test]
    fn truncates_to_max_chars() {
        let qe = QueryEncoder::new().with_max_chars(10);
        let out = qe.prepare(&"a".repeat(50)).unwrap();
        assert_eq!(out.chars().count(), 10);
    }

    #[test]
    fn truncation_is_char_boundary_safe() {
        let qe = QueryEncoder::new().with_max_chars(3);
        // multibyte chars: slicing by byte index would panic
        assert_eq!(qe.prepare("日本語のテキスト").unwrap(), "日本語");
    }

    #[test]
    fn truncation_does_not_leave_trailing_space() {
        let qe = QueryEncoder::new().with_max_chars(6);
        assert_eq!(qe.prepare("hello world").unwrap(), "hello");
    }

    #[test]
    fn prefix_is_prepended_and_not_counted_in_limit() {
        let qe = QueryEncoder::new().with_max_chars(5).with_prefix("query: ");
        assert_eq!(qe.prepare("abcdefghij").unwrap(), "query: abcde");
    }

    // ---- encode(): needs the model ----

    #[test]
    fn encode_has_expected_dim_and_unit_norm() {
        let qe = QueryEncoder::new();
        let v = qe
            .encode(&mut shared().lock().unwrap(), "hello world")
            .unwrap();
        assert_eq!(v.len(), 384);
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm = {norm}");
    }

    #[test]
    fn messy_whitespace_gives_same_vector_as_clean() {
        let qe = QueryEncoder::new();
        let mut enc = shared().lock().unwrap();
        let clean = qe.encode(&mut enc, "what is rust").unwrap();
        let messy = qe.encode(&mut enc, "  what   is \n rust  ").unwrap();
        assert!(dot(&clean, &messy) > 0.9999);
    }

    #[test]
    fn encode_empty_query_errors_before_model() {
        let qe = QueryEncoder::new();
        assert!(qe.encode(&mut shared().lock().unwrap(), "   ").is_err());
    }

    #[test]
    fn related_doc_scores_higher_than_unrelated() {
        let qe = QueryEncoder::new();
        let mut enc = shared().lock().unwrap();
        let docs = enc
            .embed_docs(&[
                "Paris is the capital of France.".to_string(),
                "Bananas are rich in potassium.".to_string(),
            ])
            .unwrap();
        let q = qe
            .encode(&mut enc, "What is the capital of France?")
            .unwrap();
        assert!(dot(&q, &docs[0]) > dot(&q, &docs[1]));
    }
}

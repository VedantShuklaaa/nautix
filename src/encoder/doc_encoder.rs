use crate::encoder::model::Encoder;

pub const DEFAULT_MAX_DOC_CHARS: usize = 2000;

/// Prepares document chunks and embeds them with the shared `Encoder`.
pub struct DocEncoder {
    max_chars: usize,
    prefix: String,
}

impl Default for DocEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DocEncoder {
    pub fn new() -> Self {
        Self {
            max_chars: DEFAULT_MAX_DOC_CHARS,
            prefix: String::new(),
        }
    }

    pub fn with_max_chars(mut self, max_chars: usize) -> Self {
        assert!(max_chars > 0);
        self.max_chars = max_chars;
        self
    }

    /// For models that expect a prefix, e.g. "passage: " for e5.
    pub fn with_prefix(mut self, prefix: &str) -> Self {
        self.prefix = prefix.to_string();
        self
    }

    /// Clean one chunk: collapse whitespace, reject empty, truncate on a
    /// char boundary, then add the model prefix.
    pub fn prepare(&self, chunk: &str) -> anyhow::Result<String> {
        let cleaned = chunk.split_whitespace().collect::<Vec<_>>().join(" ");
        if cleaned.is_empty() {
            anyhow::bail!("chunk is empty");
        }
        let cut = match cleaned.char_indices().nth(self.max_chars) {
            Some((i, _)) => cleaned[..i].trim_end(),
            None => cleaned.as_str(),
        };
        Ok(format!("{}{}", self.prefix, cut))
    }

    /// Step 0: chunks -> normalized vectors, same order as the input.
    /// Errors on an empty chunk so vector i always maps to chunk i.
    pub fn encode(&self, enc: &mut Encoder, chunks: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        let prepared = chunks
            .iter()
            .map(|c| self.prepare(c))
            .collect::<anyhow::Result<Vec<_>>>()?;
        enc.embed_docs(&prepared)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::model::test_support::{dot, shared};

    fn s(x: &str) -> String {
        x.to_string()
    }

    // ---- prepare(): no model needed, fast ----

    #[test]
    fn trims_and_collapses_whitespace() {
        let de = DocEncoder::new();
        assert_eq!(
            de.prepare("  Rust \n is\t fast.  ").unwrap(),
            "Rust is fast."
        );
    }

    #[test]
    fn empty_chunk_errors() {
        let de = DocEncoder::new();
        assert!(de.prepare("").is_err());
    }

    #[test]
    fn whitespace_only_chunk_errors() {
        let de = DocEncoder::new();
        assert!(de.prepare(" \n\t ").is_err());
    }

    #[test]
    fn truncates_to_max_chars() {
        let de = DocEncoder::new().with_max_chars(10);
        let out = de.prepare(&"a".repeat(50)).unwrap();
        assert_eq!(out.chars().count(), 10);
    }

    #[test]
    fn truncation_is_char_boundary_safe() {
        let de = DocEncoder::new().with_max_chars(3);
        assert_eq!(de.prepare("日本語のテキスト").unwrap(), "日本語");
    }

    #[test]
    fn truncation_does_not_leave_trailing_space() {
        let de = DocEncoder::new().with_max_chars(6);
        assert_eq!(de.prepare("hello world").unwrap(), "hello");
    }

    #[test]
    fn prefix_is_prepended_and_not_counted_in_limit() {
        let de = DocEncoder::new().with_max_chars(5).with_prefix("passage: ");
        assert_eq!(de.prepare("abcdefghij").unwrap(), "passage: abcde");
    }

    // ---- encode(): needs the model ----

    #[test]
    fn encode_returns_one_unit_vector_per_chunk() {
        let de = DocEncoder::new();
        let vecs = de
            .encode(&mut shared().lock().unwrap(), &[s("alpha"), s("beta")])
            .unwrap();
        assert_eq!(vecs.len(), 2);
        for v in &vecs {
            assert_eq!(v.len(), 384);
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-4, "norm = {norm}");
        }
    }

    #[test]
    fn encode_empty_batch_returns_empty() {
        let de = DocEncoder::new();
        let vecs = de.encode(&mut shared().lock().unwrap(), &[]).unwrap();
        assert!(vecs.is_empty());
    }

    #[test]
    fn encode_errors_if_any_chunk_is_empty() {
        let de = DocEncoder::new();
        let res = de.encode(&mut shared().lock().unwrap(), &[s("ok"), s("   ")]);
        assert!(res.is_err());
    }

    #[test]
    fn encode_preserves_order() {
        let de = DocEncoder::new();
        let mut enc = shared().lock().unwrap();
        let batch = de
            .encode(&mut enc, &[s("first text"), s("second text")])
            .unwrap();
        let solo = de.encode(&mut enc, &[s("second text")]).unwrap();
        assert!(dot(&batch[1], &solo[0]) > 0.999);
    }

    #[test]
    fn messy_whitespace_gives_same_vector_as_clean() {
        let de = DocEncoder::new();
        let mut enc = shared().lock().unwrap();
        let clean = de.encode(&mut enc, &[s("rust is fast")]).unwrap();
        let messy = de.encode(&mut enc, &[s("  rust   is \n fast ")]).unwrap();
        assert!(dot(&clean[0], &messy[0]) > 0.9999);
    }
}

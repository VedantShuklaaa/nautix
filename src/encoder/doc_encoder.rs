use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};

pub struct Encoder {
    model: TextEmbedding,
}

impl Encoder {
    pub fn new() -> anyhow::Result<Self> {
        let model = TextEmbedding::try_new(
            TextInitOptions::new(EmbeddingModel::AllMiniLML6V2).with_show_download_progress(true),
        )?;
        Ok(Self { model })
    }

    /// Step 0: many chunks -> many vectors (batched).
    pub fn embed_docs(&mut self, chunks: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        if chunks.is_empty() {
            return Ok(Vec::new());
        }

        let mut vecs = self.model.embed(chunks.to_vec(), Some(32))?;
        vecs.iter_mut().for_each(|v| normalize(v));
        Ok(vecs)
    }

    /// Step 1: one query -> one vector. Same model as the docs.
    pub fn embed_query(&mut self, query: &str) -> anyhow::Result<Vec<f32>> {
        let mut v = self.model.embed(vec![query.to_string()], None)?.remove(0);
        normalize(&mut v);
        Ok(v)
    }
}

/// Scale to unit length so dot product == cosine similarity.
fn normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        v.iter_mut().for_each(|x| *x /= norm);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Mutex, OnceLock};

    // Loading the model is slow, so load it once and share it across tests.
    fn shared() -> &'static Mutex<Encoder> {
        static ENC: OnceLock<Mutex<Encoder>> = OnceLock::new();
        ENC.get_or_init(|| Mutex::new(Encoder::new().expect("model load failed")))
    }

    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn s(x: &str) -> String {
        x.to_string()
    }

    #[test]
    fn query_has_expected_dim() {
        let v = shared().lock().unwrap().embed_query("hello world").unwrap();
        assert_eq!(v.len(), 384);
    }

    #[test]
    fn output_is_unit_length() {
        let v = shared().lock().unwrap().embed_query("hello world").unwrap();
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm = {norm}");
    }

    #[test]
    fn batch_returns_one_vector_per_chunk() {
        let chunks = vec![s("alpha"), s("beta"), s("gamma")];
        let vecs = shared().lock().unwrap().embed_docs(&chunks).unwrap();
        assert_eq!(vecs.len(), 3);
        assert!(vecs.iter().all(|v| v.len() == 384));
    }

    #[test]
    fn empty_batch_returns_empty() {
        let vecs = shared().lock().unwrap().embed_docs(&[]).unwrap();
        assert!(vecs.is_empty());
    }

    #[test]
    fn deterministic() {
        let mut enc = shared().lock().unwrap();
        let a = enc.embed_query("same text").unwrap();
        let b = enc.embed_query("same text").unwrap();
        assert!(dot(&a, &b) > 0.9999);
    }

    #[test]
    fn same_text_matches_across_doc_and_query_paths() {
        let mut enc = shared().lock().unwrap();
        let d = enc
            .embed_docs(&[s("rust is a systems language")])
            .unwrap()
            .remove(0);
        let q = enc.embed_query("rust is a systems language").unwrap();
        assert!(
            dot(&d, &q) > 0.999,
            "doc and query live in different spaces"
        );
    }

    #[test]
    fn related_text_scores_higher_than_unrelated() {
        let mut enc = shared().lock().unwrap();
        let docs = enc
            .embed_docs(&[
                s("Paris is the capital of France."),
                s("Bananas are rich in potassium."),
            ])
            .unwrap();
        let q = enc.embed_query("What is the capital of France?").unwrap();
        let related = dot(&q, &docs[0]);
        let unrelated = dot(&q, &docs[1]);
        assert!(
            related > unrelated,
            "related={related}, unrelated={unrelated}"
        );
    }

    #[test]
    fn batch_order_is_preserved() {
        let mut enc = shared().lock().unwrap();
        let batch = enc
            .embed_docs(&[s("first text"), s("second text")])
            .unwrap();
        let solo = enc.embed_docs(&[s("second text")]).unwrap();
        assert!(dot(&batch[1], &solo[0]) > 0.999);
    }
}

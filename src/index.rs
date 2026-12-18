use crate::{encoder::doc_encoder::Encoder, utils::chunker};

pub struct Chunk {
    pub id: usize,
    pub text: String,
    pub vector: Vec<f32>,
}

pub fn build_index(enc: &mut Encoder, text: &str) -> anyhow::Result<Vec<Chunk>> {
    let texts = chunker::chunk(text, 800, 100);
    let vecs = enc.embed_docs(&texts)?;
    Ok(texts
        .into_iter()
        .zip(vecs)
        .enumerate()
        .map(|(id, (text, vector))| Chunk { id, text, vector })
        .collect())
}

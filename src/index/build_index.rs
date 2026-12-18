use crate::encoder::model::Encoder;
use crate::index::loader::Document;
use crate::utils::chunker;

pub const CHUNK_MAX_CHARS: usize = 800;
pub const CHUNK_OVERLAP: usize = 100;
pub const EMBED_BATCH_SIZE: usize = 16;

pub struct Chunk {
    pub id: usize,
    pub text: String,
    pub vector: Vec<f32>,
}

pub fn build_index(enc: &mut Encoder, text: &str) -> anyhow::Result<Vec<Chunk>> {
    let texts = chunker::chunk(text, CHUNK_MAX_CHARS, CHUNK_OVERLAP);
    let vecs = enc.embed_docs(&texts)?;
    Ok(texts
        .into_iter()
        .zip(vecs)
        .enumerate()
        .map(|(id, (text, vector))| Chunk { id, text, vector })
        .collect())
}

/// Chunks each document separately and prepends its title to every chunk so
/// titles both influence embeddings and appear in citations.
fn collect_chunk_texts(docs: &[Document]) -> Vec<String> {
    let mut texts = Vec::new();
    for doc in docs {
        let chunks = chunker::chunk(&doc.body, CHUNK_MAX_CHARS, CHUNK_OVERLAP);
        for c in chunks {
            let text = match &doc.title {
                Some(title) => format!("# {title}\n{c}"),
                None => c,
            };
            texts.push(text);
        }
    }
    texts
}

/// Builds an index from parsed documents, calling `on_progress(done, total)`
/// after each embedding batch (`total == 0` when there is nothing to embed).
pub fn build_index_from_documents_with_progress<F>(
    enc: &mut Encoder,
    docs: &[Document],
    mut on_progress: F,
) -> anyhow::Result<Vec<Chunk>>
where
    F: FnMut(usize, usize),
{
    let texts = collect_chunk_texts(docs);
    let total_batches = texts.len().div_ceil(EMBED_BATCH_SIZE);
    if total_batches == 0 {
        on_progress(0, 0);
        return Ok(Vec::new());
    }

    let mut chunks = Vec::with_capacity(texts.len());
    let mut next_id = 0;

    for (batch_idx, batch) in texts.chunks(EMBED_BATCH_SIZE).enumerate() {
        let vecs = enc.embed_docs(batch)?;
        for (text, vector) in batch.iter().zip(vecs) {
            chunks.push(Chunk {
                id: next_id,
                text: text.clone(),
                vector,
            });
            next_id += 1;
        }
        on_progress(batch_idx + 1, total_batches);
    }

    Ok(chunks)
}

pub fn build_index_from_documents(
    enc: &mut Encoder,
    docs: &[Document],
) -> anyhow::Result<Vec<Chunk>> {
    build_index_from_documents_with_progress(enc, docs, |_, _| {})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::model::test_support::shared;

    #[test]
    fn collect_chunk_texts_prepends_titles() {
        let docs = vec![
            Document {
                title: Some("Rust".into()),
                body: "Rust is a systems language.".into(),
            },
            Document {
                title: None,
                body: "No title here.".into(),
            },
        ];
        let texts = collect_chunk_texts(&docs);
        assert_eq!(texts.len(), 2);
        assert_eq!(texts[0], "# Rust\nRust is a systems language.");
        assert_eq!(texts[1], "No title here.");
    }

    #[test]
    fn empty_documents_report_zero_progress() {
        let mut enc = shared().lock().unwrap();
        let mut seen = Vec::new();
        let chunks = build_index_from_documents_with_progress(&mut enc, &[], |done, total| {
            seen.push((done, total));
        })
        .unwrap();
        assert!(chunks.is_empty());
        assert_eq!(seen, vec![(0, 0)]);
    }

    #[test]
    fn builds_chunks_with_sequential_ids_and_progress() {
        let docs = vec![
            Document {
                title: Some("Doc A".into()),
                body: "alpha ".repeat(100),
            },
            Document {
                title: None,
                body: "beta ".repeat(100),
            },
        ];
        let mut enc = shared().lock().unwrap();
        let mut progress = Vec::new();
        let chunks = build_index_from_documents_with_progress(&mut enc, &docs, |done, total| {
            progress.push((done, total));
        })
        .unwrap();

        assert!(!chunks.is_empty());
        assert_eq!(
            chunks.iter().map(|c| c.id).collect::<Vec<_>>(),
            (0..chunks.len()).collect::<Vec<_>>()
        );
        assert!(chunks[0].text.starts_with("# Doc A\n"));
        assert!(chunks.iter().all(|c| c.vector.len() == 384));

        let (last_done, last_total) = *progress.last().unwrap();
        assert_eq!(last_done, last_total);
        assert_eq!(last_total, chunks.len().div_ceil(EMBED_BATCH_SIZE));
        assert!(
            progress
                .windows(2)
                .all(|w| w[1].0 > w[0].0 && w[1].1 == w[0].1)
        );
    }

    #[test]
    fn progress_spans_multiple_batches() {
        let mut enc = shared().lock().unwrap();
        let doc = Document {
            title: Some("Long".into()),
            body: "lorem ipsum dolor sit amet ".repeat(1200),
        };
        let mut progress = Vec::new();
        let chunks = build_index_from_documents_with_progress(&mut enc, &[doc], |done, total| {
            progress.push((done, total));
        })
        .unwrap();

        assert!(chunks.len() > EMBED_BATCH_SIZE, "need >1 batch");
        assert!(progress.len() >= 2);
        assert_eq!(
            progress.last().copied(),
            Some((progress[0].1, progress[0].1))
        );
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::encoder::model::test_support::shared;
    use crate::encoder::query_encoder::QueryEncoder;
    use crate::index::search::top_k;
    use std::time::Instant;

    const WORDS: [&str; 24] = [
        "rust",
        "ownership",
        "borrow",
        "lifetime",
        "vector",
        "embedding",
        "retrieval",
        "latency",
        "index",
        "cache",
        "thread",
        "async",
        "memory",
        "tensor",
        "query",
        "chunk",
        "model",
        "network",
        "stream",
        "packet",
        "kernel",
        "compiler",
        "heap",
        "score",
    ];

    fn synth_docs(n_docs: usize, paras: usize) -> Vec<Document> {
        let mut s: u64 = 7;
        let mut next = move || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) as usize
        };
        (0..n_docs)
            .map(|d| {
                let body = (0..paras)
                    .map(|_| {
                        (0..130)
                            .map(|_| WORDS[next() % WORDS.len()])
                            .collect::<Vec<_>>()
                            .join(" ")
                    })
                    .collect::<Vec<_>>()
                    .join("\n\n");
                Document {
                    title: Some(format!("Doc {d}")),
                    body,
                }
            })
            .collect()
    }

    fn pct(v: &[u128], p: usize) -> f64 {
        v[(v.len() * p / 100).min(v.len() - 1)] as f64 / 1000.0
    }

    /// cargo test --release bench_pipeline -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bench_pipeline() {
        let mut enc = shared().lock().unwrap();
        let qe = QueryEncoder::new();

        // load model + warm up before timing anything
        for _ in 0..5 {
            qe.encode(&mut enc, "warmup query about rust ownership")
                .unwrap();
        }

        // ---- index build ----
        let docs = synth_docs(20, 40);
        let t = Instant::now();
        let index = build_index_from_documents(&mut enc, &docs).unwrap();
        let secs = t.elapsed().as_secs_f64();
        println!(
            "build: {} chunks in {:.2} s = {:.1} chunks/s",
            index.len(),
            secs,
            index.len() as f64 / secs
        );

        // ---- query embed ----
        let q = "how does rust ownership and borrowing affect retrieval latency";
        let mut embed_ns = Vec::new();
        for _ in 0..50 {
            let t = Instant::now();
            std::hint::black_box(qe.encode(&mut enc, q).unwrap());
            embed_ns.push(t.elapsed().as_nanos());
        }
        embed_ns.sort_unstable();
        println!(
            "embed query: p50={:.2} ms  p99={:.2} ms",
            pct(&embed_ns, 50) / 1000.0,
            pct(&embed_ns, 99) / 1000.0
        );

        // ---- end to end retrieval (embed + top-4), excludes LLM ----
        let mut e2e_ns = Vec::new();
        for _ in 0..50 {
            let t = Instant::now();
            let v = qe.encode(&mut enc, q).unwrap();
            std::hint::black_box(top_k(&v, &index, 4));
            e2e_ns.push(t.elapsed().as_nanos());
        }
        e2e_ns.sort_unstable();
        println!(
            "retrieval e2e ({} chunks): p50={:.2} ms  p99={:.2} ms",
            index.len(),
            pct(&e2e_ns, 50) / 1000.0,
            pct(&e2e_ns, 99) / 1000.0
        );
    }
}

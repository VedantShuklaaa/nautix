use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::thread;

use anyhow::Context;

use crate::encoder::model::Encoder;
use crate::encoder::query_encoder::QueryEncoder;
use crate::index::build_index::{Chunk, build_index_from_documents_with_progress};
use crate::index::loader::parse_documents;

pub enum WorkerCmd {
    BuildIndex { path: PathBuf },
    EncodeQuery { request_id: u64, query: String },
}

pub enum AppEvent {
    WorkerReady,
    ModelError(String),
    Progress { label: String, ratio: f64 },
    IndexReady { chunks: Vec<Chunk> },
    IndexError(String),
    QueryEncoded { request_id: u64, vector: Vec<f32> },
    EncodeError { request_id: u64, message: String },
    LlmResult { question: String, result: Result<String, String> },
}

/// Spawns the embedding worker thread that owns the `fastembed` model.
pub fn spawn(event_tx: Sender<AppEvent>) -> Sender<WorkerCmd> {
    let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCmd>();

    thread::spawn(move || {
        let mut encoder = match Encoder::new() {
            Ok(encoder) => encoder,
            Err(error) => {
                let _ = event_tx.send(AppEvent::ModelError(error.to_string()));
                return;
            }
        };
        let _ = event_tx.send(AppEvent::WorkerReady);

        let query_encoder = QueryEncoder::new();
        while let Ok(cmd) = cmd_rx.recv() {
            match cmd {
                WorkerCmd::BuildIndex { path } => {
                    match build_index_flow(&mut encoder, &path, &event_tx) {
                        Ok(chunks) => {
                            let _ = event_tx.send(AppEvent::IndexReady { chunks });
                        }
                        Err(error) => {
                            let _ = event_tx.send(AppEvent::IndexError(error.to_string()));
                        }
                    }
                }
                WorkerCmd::EncodeQuery { request_id, query } => {
                    match query_encoder.encode(&mut encoder, &query) {
                        Ok(vector) => {
                            let _ = event_tx.send(AppEvent::QueryEncoded { request_id, vector });
                        }
                        Err(error) => {
                            let _ = event_tx.send(AppEvent::EncodeError {
                                request_id,
                                message: error.to_string(),
                            });
                        }
                    }
                }
            }
        }
    });

    cmd_tx
}

fn build_index_flow(
    encoder: &mut Encoder,
    path: &Path,
    event_tx: &Sender<AppEvent>,
) -> anyhow::Result<Vec<Chunk>> {
    let read_label = format!("Reading {}", path.display());
    let _ = event_tx.send(AppEvent::Progress {
        label: read_label.clone(),
        ratio: 0.0,
    });
    let text = read_file_with_progress(path, |fraction| {
        let _ = event_tx.send(AppEvent::Progress {
            label: read_label.clone(),
            ratio: fraction * 0.1,
        });
    })?;

    let _ = event_tx.send(AppEvent::Progress {
        label: "Parsing documents".into(),
        ratio: 0.15,
    });
    let docs = parse_documents(&text);

    let _ = event_tx.send(AppEvent::Progress {
        label: "Chunking documents".into(),
        ratio: 0.22,
    });
    let chunks = build_index_from_documents_with_progress(encoder, &docs, |done, total| {
        let fraction = if total == 0 {
            1.0
        } else {
            done as f64 / total as f64
        };
        let _ = event_tx.send(AppEvent::Progress {
            label: "Embedding chunks".into(),
            ratio: 0.25 + 0.75 * fraction,
        });
    })?;

    let _ = event_tx.send(AppEvent::Progress {
        label: "Done".into(),
        ratio: 1.0,
    });
    Ok(chunks)
}

fn read_file_with_progress<F>(path: &Path, mut on_progress: F) -> anyhow::Result<String>
where
    F: FnMut(f64),
{
    let mut file = File::open(path)
        .with_context(|| format!("failed to open knowledge file `{}`", path.display()))?;
    let total = file.metadata().map(|m| m.len()).unwrap_or(0);

    let mut bytes = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("failed to read `{}`", path.display()))?;
        if n == 0 {
            break;
        }
        bytes.extend_from_slice(&buf[..n]);
        if total > 0 {
            on_progress((bytes.len() as f64 / total as f64).min(1.0));
        }
    }
    if total == 0 {
        on_progress(1.0);
    }

    String::from_utf8(bytes).with_context(|| format!("`{}` is not valid UTF-8", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "nautix_worker_{}_{}_{}.md",
            std::process::id(),
            name,
            nanos
        ))
    }

    #[test]
    fn reads_file_and_reports_progress() {
        let path = temp_path("read");
        fs::write(&path, "hello knowledge").unwrap();
        let mut progress = Vec::new();
        let text = read_file_with_progress(&path, |f| progress.push(f)).unwrap();
        assert_eq!(text, "hello knowledge");
        assert!(!progress.is_empty());
        assert_eq!(progress.last().copied(), Some(1.0));
        assert!(progress.windows(2).all(|w| w[1] >= w[0]));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn missing_file_errors() {
        let path = temp_path("missing");
        assert!(read_file_with_progress(&path, |_| {}).is_err());
    }

    #[test]
    fn invalid_utf8_errors() {
        let path = temp_path("utf8");
        fs::write(&path, [0xff, 0xfe, 0xfd]).unwrap();
        assert!(read_file_with_progress(&path, |_| {}).is_err());
        let _ = fs::remove_file(&path);
    }
}

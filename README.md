# Nautix

Nautix is a local, terminal-based Retrieval-Augmented Generation (RAG) system written in Rust.

It is built according to the pipeline described in the research paper **“Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks”** (Lewis et al., 2021; [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)), with pragmatic simplifications noted below.

### Main menu

![Nautix Menu](assets/main.png)

## How it maps to the paper

| Paper stage | Nautix implementation |
| --- | --- |
| 0. Chunk + embed + index | `knowledge.md` is split into documents and chunks (`src/utils/chunker.rs`), embedded with `fastembed` (`AllMiniLML6V2`, 384 dimensions), and stored as an in-memory vector index (`src/index/build_index.rs`). |
| 1. Encode query | `QueryEncoder` embeds the query with the same model and normalizes it (`src/encoder/query_encoder.rs`). |
| 2. Top-k retrieval | Exact maximum inner product search using a min-heap of size `k = 4` (`src/index/search.rs`). |
| 3. Softmax | **Skipped.** Ranking with the min-heap preserves the best matches; retrieval probabilities are not needed for this pipeline. |
| 4. Generation | Retrieved chunks are formatted into a context prompt (`build_rag_prompt`) and sent to an LLM through the **rig** crate (`src/llm/router.rs`). DeepSeek V4.1 Flash is the default, with Claude Opus 5.5 and OpenAI GPT-6.2 Sol Pro selectable. |
| 5–6. Marginalize + argmax | Not implemented; this build uses the simplified single-pass retrieve-then-generate form rather than the paper's marginalization over retrieved documents. |
| 7. Training | Out of scope. |

## Features

* Interactive terminal UI built with `ratatui` and `crossterm`.
* Loads and indexes `knowledge.md` on startup with progress bars.
* **Ask questions** against your indexed knowledge (top-k = 4).
* **Update knowledge** without restarting: re-reads and re-indexes `knowledge.md` with live progress.
* **Add / switch model**: choose DeepSeek (default), Anthropic, or OpenAI, and save the API key to `.env` from the UI.
* API keys stay in `.env` (gitignored, `chmod 600` on Unix) and are masked in the TUI.
* Loading bars for reading, parsing/chunking, and embedding; spinners for model loading and generation.

## Requirements

* Rust (edition 2024)
* Internet access on first run to download the `fastembed` model (cached in `.fastembed_cache`)
* An API key for at least one supported provider

## Setup

1. Copy the example env file (optional — you can also add a key from the TUI):
   ```bash
   cp .env.example .env
   ```
2. Fill in the key for your provider, or leave it blank and use **Add / switch model** inside the app:
   ```dotenv
   LLM_PROVIDER=deepseek
   DEEPSEEK_API_KEY=
   ANTHROPIC_API_KEY=
   OPENAI_API_KEY=
   ```
3. Run the app:
   ```bash
   cargo run --release
   ```

## Knowledge file format

Edit `knowledge.md` in the project root. Documents are separated by a line containing `---`. Each document can start with an optional `# Title`; the title is prepended to every chunk from that document so it appears in retrieval context and answers.

```markdown
# Rust Ownership
Rust tracks ownership at compile time.

---
# RAG
Retrieval-augmented generation combines retrieval with generation.
```

After editing, choose **Update knowledge** in the menu (or restart the app) to rebuild the index.

## Using the TUI

| Screen | Controls |
| --- | --- |
| Main menu | `↑/↓` or `j/k` select · `Enter` open · `q` quit |
| Chat | Type question · `Enter` send · `↑/↓` / `PageUp`/`PageDown` scroll · `Esc` back |
| Add / switch model | `↑/↓` select provider · `Enter` choose · `Esc` back |
| API key input | Type masked key · `Enter` save to `.env` · `Esc` back |
| Status | `Esc` back |
| Anywhere | `Ctrl+C` quits |

The chat keeps a scrollable session transcript with the retrieved sources (chunk id, score, preview) shown under each answer.

## Configuration

| Variable / path | Default | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` (in `.env`) | `deepseek` | Active provider: `deepseek`, `anthropic`, or `openai` |
| `DEEPSEEK_API_KEY` | — | DeepSeek API key |
| `ANTHROPIC_API_KEY` | — | Anthropic API key |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `DOCS_PATH` (env) | `knowledge.md` | Knowledge file to index |
| `TOP_K` (code constant) | `4` | Number of chunks retrieved per query |

## Project structure

```
knowledge.md              Corpus to index
.env.example              Example environment configuration
src/
  main.rs                 Entry point
  config.rs               .env parsing and safe key/provider updates
  encoder/                fastembed wrapper, document/query encoders
  index/
    loader.rs             knowledge.md parser
    build_index.rs        chunking, embedding, progress callbacks
    search.rs             exact top-k search with a min-heap
  llm/
    router.rs             rig-based provider router + RAG prompt builder
  tui/
    mod.rs                terminal setup and event loop
    app.rs                UI state and key handling
    ui.rs                 ratatui rendering, gauges, spinners
    worker.rs             background embedding worker and progress events
  utils/
    chunker.rs            recursive text chunking with overlap
```

## Testing

```bash
cargo test
```

Unit tests cover chunking, encoding, exact top-k search, `knowledge.md` parsing, progress-aware index building, `.env` reading/updating, provider routing, prompt construction, and TUI helper logic. No live LLM API calls are made in tests.

## Benchmarks

Exact top-k (k = 4) search over random unit vectors, 384 dimensions.

```
cargo test --release bench_top_k -- --ignored --nocapture
```

| Chunks  | p50     | p99     | Before dot-product fix |
| ------- | ------- | ------- | ---------------------- |
| 1,000   | 23 µs   | 33 µs   | 122 µs                 |
| 10,000  | 234 µs  | 308 µs  | 1.17 ms                |
| 100,000 | 2.41 ms | 3.56 ms | 11.7 ms                |

Measured on: Apple M5 Air, single thread, release build.

`dot` accumulates into 8 independent lanes. Float addition isn't associative, so the compiler can't vectorize a single-accumulator sum on its own; independent lanes remove that dependency and give a ~5x speedup.

Pipeline (synthetic corpus of 1,073 chunks, Apple M5, release build):

```
cargo test --release bench_pipeline -- --ignored --nocapture
```

| Stage                         | Result          |
| ----------------------------- | --------------- |
| Query embed (MiniLM)          | 3.56 ms p50     |
| Retrieval e2e (embed + top-4) | 3.59 ms p50     |
| Index build                   | 60 chunks/s     |

Query embedding accounts for >99% of retrieval latency; the top-4 search itself is ~25 µs at this size.

## Limitations / future work

* The index is rebuilt in memory each run; persisting embeddings to disk is a later optimization.
* Brute-force search is fine for small corpora; HNSW or a vector database can replace it at scale.
* The paper's softmax / marginalization / argmax steps are intentionally omitted.
* Conversation history is displayed but not sent back to the model; each question is answered independently from retrieved context.
* Only `knowledge.md` is indexed; per-document metadata and multi-file corpora are future extensions.

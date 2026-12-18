use rig_core::DynModel;
use rig_core::catalog::Catalog;
use rig_core::completion::{CompletionRequest, Message};
use rig_core::operation::Completion;
use rig_core::providers::registry::ConnectOptions;

use crate::index::build_index::Chunk;
use crate::index::search::Hit;

pub const DEFAULT_PROVIDER: &str = "deepseek";
pub const PROVIDERS: [&str; 3] = ["deepseek", "anthropic", "openai"];
pub const DEEPSEEK_MODEL: &str = "deepseek/deepseek-v4.1-flash";
pub const ANTHROPIC_MODEL: &str = "anthropic/claude-opus-5-5";
pub const OPENAI_MODEL: &str = "openai/gpt-6.2-sol-pro";

pub const SYSTEM_PROMPT: &str = "\
Answer the user's question using only the provided context.
Cite sources by their [number] tags.
If the context does not contain enough information, say so instead of guessing.";

#[derive(Clone)]
pub struct LlmRouter {
    model: DynModel<Completion>,
}

/// Normalizes a provider name to its canonical spelling.
pub fn canonical_provider(provider: &str) -> anyhow::Result<&'static str> {
    match provider.trim().to_ascii_lowercase().as_str() {
        "deepseek" => Ok("deepseek"),
        "anthropic" | "claude" => Ok("anthropic"),
        "openai" => Ok("openai"),
        other => anyhow::bail!(
            "unknown LLM_PROVIDER `{other}`; expected deepseek, anthropic, or openai"
        ),
    }
}

/// Maps a provider name to its rig catalog model reference.
pub fn model_ref_for(provider: &str) -> anyhow::Result<&'static str> {
    Ok(match canonical_provider(provider)? {
        "deepseek" => DEEPSEEK_MODEL,
        "anthropic" => ANTHROPIC_MODEL,
        "openai" => OPENAI_MODEL,
        _ => unreachable!("canonical_provider only returns known providers"),
    })
}

impl LlmRouter {
    /// Builds the router from `LLM_PROVIDER` in `.env`/environment.
    /// Defaults to DeepSeek when the variable is unset.
    pub fn from_env() -> anyhow::Result<Self> {
        dotenvy::dotenv().ok();

        let provider =
            std::env::var("LLM_PROVIDER").unwrap_or_else(|_| DEFAULT_PROVIDER.to_string());
        let model_ref = model_ref_for(&provider)?;

        Ok(Self {
            model: Catalog::builtin().connect(model_ref)?,
        })
    }

    /// Builds the router from an explicit provider and API key.
    pub fn from_config(provider: &str, api_key: &str) -> anyhow::Result<Self> {
        let model_ref = model_ref_for(provider)?;
        let options = ConnectOptions::new().api_key(api_key);
        Ok(Self {
            model: Catalog::builtin().connect_with(model_ref, options)?,
        })
    }

    pub async fn generate(&self, system: &str, prompt: &str) -> anyhow::Result<String> {
        let request = CompletionRequest::new(Message::user(prompt)).preamble(system);
        let response = self.model.call(request).await?;
        Ok(response.text())
    }
}

/// Builds the user prompt for generation from retrieved hits.
/// Hits are already ranked best-first by `top_k`.
pub fn build_rag_prompt(query: &str, hits: &[Hit], chunks: &[Chunk]) -> String {
    let mut context = String::new();

    for (i, hit) in hits.iter().enumerate() {
        let Some(chunk) = chunks.iter().find(|c| c.id == hit.id) else {
            continue;
        };
        context.push_str(&format!("[{}] {}\n\n", i + 1, chunk.text.trim()));
    }

    if context.is_empty() {
        context.push_str("(no relevant context found)\n");
    }

    format!("Context:\n{context}\nQuestion: {query}\n\nAnswer:")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(id: usize, text: &str) -> Chunk {
        Chunk {
            id,
            text: text.to_string(),
            vector: Vec::new(),
        }
    }

    fn hit(id: usize) -> Hit {
        Hit { id, score: 1.0 }
    }

    #[test]
    fn maps_known_providers_to_catalog_models() {
        assert_eq!(model_ref_for("deepseek").unwrap(), DEEPSEEK_MODEL);
        assert_eq!(model_ref_for("anthropic").unwrap(), ANTHROPIC_MODEL);
        assert_eq!(model_ref_for("claude").unwrap(), ANTHROPIC_MODEL);
        assert_eq!(model_ref_for("OPENAI").unwrap(), OPENAI_MODEL);
        assert_eq!(model_ref_for("  DeepSeek  ").unwrap(), DEEPSEEK_MODEL);
    }

    #[test]
    fn rejects_unknown_provider() {
        assert!(model_ref_for("gemini").is_err());
        assert!(model_ref_for("").is_err());
    }

    #[test]
    fn prompt_orders_context_and_preserves_ranking() {
        let chunks = vec![chunk(0, "first doc"), chunk(1, "second doc")];
        let hits = vec![hit(1), hit(0)];
        let prompt = build_rag_prompt("what?", &hits, &chunks);

        assert!(prompt.contains("Context:\n[1] second doc\n\n[2] first doc\n\n"));
        assert!(prompt.contains("Question: what?\n\nAnswer:"));
    }

    #[test]
    fn prompt_trims_chunk_text() {
        let chunks = vec![chunk(3, "  padded  \n")];
        let prompt = build_rag_prompt("q", &[hit(3)], &chunks);
        assert!(prompt.contains("[1] padded\n\n"));
    }

    #[test]
    fn prompt_skips_unknown_hit_ids() {
        let chunks = vec![chunk(5, "known")];
        let hits = vec![hit(99), hit(5)];
        let prompt = build_rag_prompt("q", &hits, &chunks);
        // Numbering follows hit position, so the known hit keeps [2].
        assert!(prompt.contains("[2] known"));
        assert!(!prompt.contains("[1]"));
    }

    #[test]
    fn prompt_handles_empty_hits_and_chunks() {
        let prompt = build_rag_prompt("q", &[], &[]);
        assert!(prompt.contains("(no relevant context found)"));
        assert!(prompt.contains("Question: q"));
    }
}

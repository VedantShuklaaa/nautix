use std::collections::HashMap;
use std::fs;
use std::path::Path;

use anyhow::Context;

use crate::llm::router::{DEFAULT_PROVIDER, canonical_provider};

/// Environment variable holding the API key for a provider.
pub fn provider_env_var(provider: &str) -> anyhow::Result<&'static str> {
    Ok(match canonical_provider(provider)? {
        "deepseek" => "DEEPSEEK_API_KEY",
        "anthropic" => "ANTHROPIC_API_KEY",
        "openai" => "OPENAI_API_KEY",
        _ => unreachable!("canonical_provider only returns known providers"),
    })
}

fn parse_env(text: &str) -> HashMap<String, String> {
    let mut values = HashMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let trimmed = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim_start();
        let Some((key, value)) = trimmed.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        let value = unquote(value.trim());
        values.insert(key.to_string(), value.to_string());
    }
    values
}

fn unquote(value: &str) -> &str {
    for quote in ['"', '\''] {
        if let Some(inner) = value
            .strip_prefix(quote)
            .and_then(|v| v.strip_suffix(quote))
        {
            return inner;
        }
    }
    value
}

fn line_key(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return None;
    }
    let trimmed = trimmed.strip_prefix("export ").unwrap_or(trimmed).trim_start();
    trimmed.split_once('=').map(|(key, _)| key.trim())
}

/// Reads `LLM_PROVIDER` from the env file, defaulting to DeepSeek.
pub fn load_provider(path: &Path) -> String {
    let text = fs::read_to_string(path).unwrap_or_default();
    let values = parse_env(&text);
    values
        .get("LLM_PROVIDER")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .and_then(|v| canonical_provider(&v).ok().map(str::to_string))
        .unwrap_or_else(|| DEFAULT_PROVIDER.to_string())
}

/// Reads the API key for `provider` from the env file; empty values count as unset.
pub fn load_api_key(path: &Path, provider: &str) -> Option<String> {
    let var = provider_env_var(provider).ok()?;
    let text = fs::read_to_string(path).ok()?;
    parse_env(&text)
        .get(var)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

/// Writes/updates `LLM_PROVIDER` and the provider's API key in the env file,
/// preserving comments, unrelated lines, and other providers' keys.
pub fn update_env(path: &Path, provider: &str, api_key: &str) -> anyhow::Result<()> {
    let provider = canonical_provider(provider)?;
    let key = api_key.trim();
    if key.is_empty() || key.contains(['\n', '\r']) {
        anyhow::bail!("API key must be a non-empty single line");
    }
    let key_var = provider_env_var(provider)?;

    let existing = fs::read_to_string(path).unwrap_or_default();
    let mut lines: Vec<String> = Vec::new();
    let mut provider_replaced = false;
    let mut key_replaced = false;

    for line in existing.lines() {
        match line_key(line) {
            Some("LLM_PROVIDER") if !provider_replaced => {
                lines.push(format!("LLM_PROVIDER={provider}"));
                provider_replaced = true;
            }
            Some(name) if name == key_var && !key_replaced => {
                lines.push(format!("{key_var}={key}"));
                key_replaced = true;
            }
            _ => lines.push(line.to_string()),
        }
    }

    if !provider_replaced {
        lines.push(format!("LLM_PROVIDER={provider}"));
    }
    if !key_replaced {
        lines.push(format!("{key_var}={key}"));
    }

    let mut out = lines.join("\n");
    out.push('\n');
    fs::write(path, out)
        .with_context(|| format!("failed to write env file `{}`", path.display()))?;

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o600);
        fs::set_permissions(path, perms).with_context(|| {
            format!("failed to restrict permissions on `{}`", path.display())
        })?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "nautix_config_{}_{}_{}_{}.env",
            std::process::id(),
            name,
            nanos,
            n
        ))
    }

    #[test]
    fn parses_values_comments_and_quotes() {
        let vals = parse_env(
            "# comment\nDEEPSEEK_API_KEY = \"abc123\"\nexport LLM_PROVIDER='openai'\nEMPTY=\n",
        );
        assert_eq!(vals.get("DEEPSEEK_API_KEY").map(String::as_str), Some("abc123"));
        assert_eq!(vals.get("LLM_PROVIDER").map(String::as_str), Some("openai"));
        assert_eq!(vals.get("EMPTY").map(String::as_str), Some(""));
    }

    #[test]
    fn load_provider_defaults_to_deepseek() {
        let path = temp_path("missing_provider");
        assert_eq!(load_provider(&path), "deepseek");
    }

    #[test]
    fn load_provider_normalizes_and_falls_back_on_unknown() {
        let path = temp_path("provider");
        fs::write(&path, "LLM_PROVIDER=claude\n").unwrap();
        assert_eq!(load_provider(&path), "anthropic");
        fs::write(&path, "LLM_PROVIDER=nope\n").unwrap();
        assert_eq!(load_provider(&path), "deepseek");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn load_api_key_reads_selected_provider_only() {
        let path = temp_path("key");
        fs::write(&path, "DEEPSEEK_API_KEY=ds\nOPENAI_API_KEY=\n").unwrap();
        assert_eq!(load_api_key(&path, "deepseek").as_deref(), Some("ds"));
        assert_eq!(load_api_key(&path, "openai"), None);
        assert_eq!(load_api_key(&path, "anthropic"), None);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn update_env_creates_file_and_appends_missing() {
        let path = temp_path("create");
        update_env(&path, "deepseek", "ds-key").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("LLM_PROVIDER=deepseek"));
        assert!(text.contains("DEEPSEEK_API_KEY=ds-key"));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn update_env_preserves_unrelated_lines_and_other_keys() {
        let path = temp_path("preserve");
        fs::write(
            &path,
            "# header\nCUSTOM=keep\nLLM_PROVIDER=deepseek\nDEEPSEEK_API_KEY=old\nOPENAI_API_KEY=open\n",
        )
        .unwrap();
        update_env(&path, "anthropic", "ant-key").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("# header"));
        assert!(text.contains("CUSTOM=keep"));
        assert!(text.contains("DEEPSEEK_API_KEY=old"));
        assert!(text.contains("OPENAI_API_KEY=open"));
        assert!(text.contains("LLM_PROVIDER=anthropic"));
        assert!(text.contains("ANTHROPIC_API_KEY=ant-key"));
        assert_eq!(text.matches("LLM_PROVIDER=").count(), 1);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn update_env_replaces_existing_key_and_provider() {
        let path = temp_path("replace");
        fs::write(
            &path,
            "LLM_PROVIDER=openai\nOPENAI_API_KEY=old\nOTHER=x\n",
        )
        .unwrap();
        update_env(&path, "openai", "new").unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(text.contains("LLM_PROVIDER=openai"));
        assert!(text.contains("OPENAI_API_KEY=new"));
        assert!(!text.contains("OPENAI_API_KEY=old"));
        assert!(text.contains("OTHER=x"));
        assert_eq!(text.matches("OPENAI_API_KEY=").count(), 1);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn update_env_rejects_bad_input() {
        let path = temp_path("bad");
        assert!(update_env(&path, "nope", "k").is_err());
        assert!(update_env(&path, "deepseek", "   ").is_err());
        assert!(update_env(&path, "deepseek", "a\nb").is_err());
        assert!(!path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn update_env_sets_private_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let path = temp_path("perms");
        update_env(&path, "openai", "k").unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn provider_env_var_maps_providers() {
        assert_eq!(provider_env_var("deepseek").unwrap(), "DEEPSEEK_API_KEY");
        assert_eq!(provider_env_var("claude").unwrap(), "ANTHROPIC_API_KEY");
        assert_eq!(provider_env_var("openai").unwrap(), "OPENAI_API_KEY");
        assert!(provider_env_var("other").is_err());
    }
}

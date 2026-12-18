use std::fs;
use std::path::Path;

use anyhow::Context;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Document {
    pub title: Option<String>,
    pub body: String,
}

/// Loads documents from a file where `---` separates records and an optional
/// leading `# Title` names each document.
pub fn load_file(path: &Path) -> anyhow::Result<Vec<Document>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read knowledge file `{}`", path.display()))?;
    Ok(parse_documents(&text))
}

/// Parses the in-memory knowledge format. Handles LF and CRLF line endings.
pub fn parse_documents(text: &str) -> Vec<Document> {
    let mut docs = Vec::new();
    let mut lines: Vec<&str> = Vec::new();

    for line in text.lines() {
        // `str::lines` strips both `\n` and `\r\n`, so `trim` only handles
        // stray spaces around the separator.
        if line.trim() == "---" {
            push_document(&lines, &mut docs);
            lines.clear();
        } else {
            lines.push(line);
        }
    }
    push_document(&lines, &mut docs);

    docs
}

fn push_document(lines: &[&str], docs: &mut Vec<Document>) {
    let mut start = 0;
    let mut end = lines.len();

    while start < end && lines[start].trim().is_empty() {
        start += 1;
    }
    while end > start && lines[end - 1].trim().is_empty() {
        end -= 1;
    }
    if start == end {
        return;
    }

    let first = lines[start].trim();
    let (title, body_start) = match first.strip_prefix("# ") {
        Some(title) if !title.trim().is_empty() => (Some(title.trim().to_string()), start + 1),
        Some(_) => (None, start + 1),
        None => (None, start),
    };

    let body = lines[body_start..end].join("\n").trim().to_string();
    docs.push(Document { title, body });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_documents_and_extracts_titles() {
        let text = "\
# Rust Ownership
Rust tracks ownership at compile time.

---
# RAG
Retrieval-augmented generation combines retrieval and generation.
";
        let docs = parse_documents(text);
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].title.as_deref(), Some("Rust Ownership"));
        assert_eq!(docs[0].body, "Rust tracks ownership at compile time.");
        assert_eq!(docs[1].title.as_deref(), Some("RAG"));
        assert!(docs[1].body.contains("Retrieval-augmented"));
    }

    #[test]
    fn handles_crlf_and_spaced_separators() {
        let text = "# One\r\nbody one\r\n  ---  \r\n# Two\r\nbody two\r\n";
        let docs = parse_documents(text);
        assert_eq!(docs.len(), 2);
        assert_eq!(docs[0].title.as_deref(), Some("One"));
        assert_eq!(docs[1].body, "body two");
    }

    #[test]
    fn document_without_title_works() {
        let docs = parse_documents("plain body\ntwo lines");
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].title, None);
        assert_eq!(docs[0].body, "plain body\ntwo lines");
    }

    #[test]
    fn skips_empty_records() {
        let text = "\n---\n\n---\n# Real\ncontent\n---\n   \n";
        let docs = parse_documents(text);
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].title.as_deref(), Some("Real"));
    }

    #[test]
    fn title_only_document_keeps_empty_body() {
        let docs = parse_documents("# Only Title");
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].title.as_deref(), Some("Only Title"));
        assert!(docs[0].body.is_empty());
    }

    #[test]
    fn empty_input_gives_no_documents() {
        assert!(parse_documents("   \n\n---\n").is_empty());
    }
}

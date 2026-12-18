const SEPARATORS: [&str; 4] = ["\n\n", "\n", ". ", " "];

/// Split `text` into chunks of at most `max_chars`, with ~`overlap` chars shared
/// between consecutive chunks.
pub fn chunk(text: &str, max_chars: usize, overlap: usize) -> Vec<String> {
    assert!(max_chars > 0 && overlap < max_chars);
    let pieces = split_recursive(text, &SEPARATORS, max_chars);
    merge(pieces, max_chars, overlap)
}

/// Break text into pieces that are each <= max, trying the biggest separator first.
fn split_recursive(text: &str, seps: &[&str], max: usize) -> Vec<String> {
    if text.chars().count() <= max {
        return vec![text.to_string()];
    }
    let Some((sep, rest)) = seps.split_first() else {
        return hard_split(text, max); // no separators left
    };
    let mut out = Vec::new();
    for part in text.split_inclusive(*sep) {
        if part.chars().count() <= max {
            out.push(part.to_string());
        } else {
            out.extend(split_recursive(part, rest, max)); // too big: try next separator
        }
    }
    out
}

fn hard_split(text: &str, max: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    chars.chunks(max).map(|c| c.iter().collect()).collect()
}

/// Greedily pack pieces into chunks, carrying an overlap tail into the next chunk.
fn merge(pieces: Vec<String>, max: usize, overlap: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    let mut cur_len = 0;

    for p in pieces {
        let p_len = p.chars().count();
        if cur_len + p_len > max && !cur.is_empty() {
            let done = cur.trim();
            if !done.is_empty() {
                chunks.push(done.to_string());
            }
            let tail = overlap_tail(&cur, overlap);
            let tail_len = tail.chars().count();
            if tail_len + p_len <= max {
                cur = tail;
                cur_len = tail_len;
            } else {
                cur = String::new();
                cur_len = 0;
            }
        }
        cur.push_str(&p);
        cur_len += p_len;
    }
    let last = cur.trim();
    if !last.is_empty() {
        chunks.push(last.to_string());
    }
    chunks
}

/// Last `overlap` chars of `s`, snapped forward to a word boundary.
fn overlap_tail(s: &str, overlap: usize) -> String {
    if overlap == 0 {
        return String::new();
    }
    let chars: Vec<char> = s.chars().collect();
    let start = chars.len().saturating_sub(overlap);
    let tail: String = chars[start..].iter().collect();
    if start == 0 {
        return tail;
    }
    match tail.find(char::is_whitespace) {
        Some(i) => tail[i..].trim_start().to_string(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_is_one_chunk() {
        assert_eq!(chunk("hello world", 100, 10), vec!["hello world"]);
    }

    #[test]
    fn respects_max_size() {
        let text = "Para one is here.\n\nPara two is here. It has two sentences.\n\nPara three.";
        for c in chunk(text, 30, 5) {
            assert!(c.chars().count() <= 30, "too long: {c:?}");
        }
    }

    #[test]
    fn splits_on_paragraphs_first() {
        let text = "aaaa aaaa\n\nbbbb bbbb";
        assert_eq!(chunk(text, 12, 0), vec!["aaaa aaaa", "bbbb bbbb"]);
    }

    #[test]
    fn hard_splits_when_no_separator() {
        let text = "x".repeat(25);
        let chunks = chunk(&text, 10, 0);
        assert_eq!(chunks.len(), 3);
        assert!(chunks.iter().all(|c| c.chars().count() <= 10));
    }

    #[test]
    fn overlap_is_shared() {
        let text = "one two three four five six seven eight nine ten";
        let chunks = chunk(text, 20, 8);
        assert!(chunks.len() > 1);
        let first_last_word = chunks[0].split_whitespace().last().unwrap();
        assert!(chunks[1].contains(first_last_word));
    }
}

use std::path::PathBuf;
use std::sync::mpsc::Sender;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tokio::runtime::Handle;

use crate::config;
use crate::index::build_index::Chunk;
use crate::index::search::{Hit, top_k};
use crate::llm::router::{LlmRouter, PROVIDERS, SYSTEM_PROMPT, build_rag_prompt};
use crate::tui::worker::{AppEvent, WorkerCmd};

pub const TOP_K: usize = 4;
pub const MENU_OPTIONS: [&str; 5] = [
    "Ask a question",
    "Update knowledge",
    "Add / switch model",
    "Status",
    "Quit",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Screen {
    Menu,
    Chat,
    Models,
    KeyInput,
    Status,
    Loading,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadingPurpose {
    Startup,
    UpdateKnowledge,
}

#[derive(Debug, Clone)]
pub struct Busy {
    pub label: String,
    pub ratio: Option<f64>,
}

#[derive(Debug, Clone)]
pub struct ChatEntry {
    pub question: String,
    pub answer: String,
    pub sources: Vec<String>,
}

struct PendingAsk {
    request_id: u64,
    question: String,
    sources: Vec<String>,
}

pub struct App {
    pub screen: Screen,
    pub menu_selected: usize,
    pub provider_selected: usize,
    pub query_input: String,
    pub key_input: String,
    pub status: Option<String>,
    pub error: Option<String>,
    pub router: Option<LlmRouter>,
    pub provider: String,
    pub configured: [bool; 3],
    pub chunks: Vec<Chunk>,
    pub chunks_loaded: bool,
    pub chat: Vec<ChatEntry>,
    /// Lines scrolled up from the bottom of the chat transcript.
    pub chat_scroll: u16,
    pub busy: Option<Busy>,
    pub loading_purpose: LoadingPurpose,
    pub spinner_tick: usize,
    pub config_path: PathBuf,
    pub docs_path: PathBuf,
    worker_tx: Sender<WorkerCmd>,
    pending_provider: Option<String>,
    pending_ask: Option<PendingAsk>,
    next_request_id: u64,
}

impl App {
    pub fn new(config_path: PathBuf, docs_path: PathBuf, worker_tx: Sender<WorkerCmd>) -> Self {
        let provider = config::load_provider(&config_path);
        let mut configured = [false; 3];
        for (i, p) in PROVIDERS.iter().enumerate() {
            configured[i] = config::load_api_key(&config_path, p).is_some();
        }

        let mut router = None;
        let mut error = None;
        if let Some(key) = config::load_api_key(&config_path, &provider) {
            match LlmRouter::from_config(&provider, &key) {
                Ok(r) => router = Some(r),
                Err(e) => error = Some(format!("Model setup failed: {e}")),
            }
        }

        Self {
            screen: Screen::Loading,
            menu_selected: 0,
            provider_selected: PROVIDERS.iter().position(|p| *p == provider).unwrap_or(0),
            query_input: String::new(),
            key_input: String::new(),
            status: None,
            error,
            router,
            provider,
            configured,
            chunks: Vec::new(),
            chunks_loaded: false,
            chat: Vec::new(),
            chat_scroll: 0,
            busy: Some(Busy {
                label: "Loading embedding model...".into(),
                ratio: None,
            }),
            loading_purpose: LoadingPurpose::Startup,
            spinner_tick: 0,
            config_path,
            docs_path,
            worker_tx,
            pending_provider: None,
            pending_ask: None,
            next_request_id: 0,
        }
    }

    pub fn tick(&mut self) {
        self.spinner_tick = self.spinner_tick.wrapping_add(1);
    }

    pub fn key_target_provider(&self) -> &str {
        self.pending_provider.as_deref().unwrap_or("")
    }

    pub fn handle_event(
        &mut self,
        event: AppEvent,
        handle: &Handle,
        event_tx: &Sender<AppEvent>,
    ) {
        match event {
            AppEvent::WorkerReady => {
                if !self.chunks_loaded {
                    self.start_indexing(LoadingPurpose::Startup);
                }
            }
            AppEvent::ModelError(message) => {
                self.busy = None;
                self.screen = Screen::Menu;
                self.error = Some(format!("Embedding model failed to load: {message}"));
            }
            AppEvent::Progress { label, ratio } => {
                if let Some(busy) = &mut self.busy {
                    busy.label = label;
                    busy.ratio = Some(ratio.clamp(0.0, 1.0));
                }
            }
            AppEvent::IndexReady { chunks } => {
                let count = chunks.len();
                self.chunks = chunks;
                self.chunks_loaded = true;
                self.busy = None;
                self.screen = Screen::Menu;
                self.error = None;
                self.status = Some(if count == 0 {
                    format!(
                        "No chunks found in {}. Add content and run Update knowledge.",
                        self.docs_path.display()
                    )
                } else {
                    format!(
                        "Indexed {count} chunks from {}",
                        self.docs_path.display()
                    )
                });
            }
            AppEvent::IndexError(message) => {
                self.busy = None;
                self.screen = Screen::Menu;
                self.error = Some(format!("Knowledge update failed: {message}"));
            }
            AppEvent::QueryEncoded {
                request_id,
                vector,
            } => {
                let Some(pending) = self.pending_ask.take() else {
                    return;
                };
                if pending.request_id != request_id {
                    self.pending_ask = Some(pending);
                    return;
                }
                self.generate_answer(pending, vector, handle, event_tx);
            }
            AppEvent::EncodeError {
                request_id,
                message,
            } => {
                if self
                    .pending_ask
                    .as_ref()
                    .is_some_and(|p| p.request_id == request_id)
                {
                    self.pending_ask = None;
                    self.busy = None;
                    self.error = Some(format!("Query encoding failed: {message}"));
                }
            }
            AppEvent::LlmResult { question, result } => {
                let pending = self.pending_ask.take();
                self.busy = None;
                match result {
                    Ok(answer) => {
                        let sources = pending.map(|p| p.sources).unwrap_or_default();
                        self.chat.push(ChatEntry {
                            question,
                            answer,
                            sources,
                        });
                        self.chat_scroll = 0;
                        self.error = None;
                    }
                    Err(message) => {
                        self.error = Some(format!("LLM request failed: {message}"));
                    }
                }
            }
        }
    }

    /// Returns `true` when the app should exit.
    pub fn handle_key(&mut self, key: KeyEvent) -> bool {
        if key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c') | KeyCode::Char('C'))
        {
            return true;
        }

        match self.screen {
            Screen::Menu => self.handle_menu_key(key),
            Screen::Chat => self.handle_chat_key(key),
            Screen::Models => self.handle_models_key(key),
            Screen::KeyInput => self.handle_key_input_key(key),
            Screen::Status => {
                if matches!(key.code, KeyCode::Esc | KeyCode::Enter) {
                    self.screen = Screen::Menu;
                }
                false
            }
            Screen::Loading => false,
        }
    }

    fn handle_menu_key(&mut self, key: KeyEvent) -> bool {
        let len = MENU_OPTIONS.len();
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                self.menu_selected = (self.menu_selected + len - 1) % len;
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.menu_selected = (self.menu_selected + 1) % len;
            }
            KeyCode::Enter => return self.activate_menu(),
            KeyCode::Char('q') => return true,
            _ => {}
        }
        false
    }

    fn activate_menu(&mut self) -> bool {
        match self.menu_selected {
            0 => {
                self.screen = Screen::Chat;
                self.error = None;
                self.status = None;
            }
            1 => self.start_indexing(LoadingPurpose::UpdateKnowledge),
            2 => {
                self.provider_selected = PROVIDERS
                    .iter()
                    .position(|p| *p == self.provider)
                    .unwrap_or(0);
                self.screen = Screen::Models;
                self.error = None;
            }
            3 => {
                self.screen = Screen::Status;
                self.error = None;
            }
            4 => return true,
            _ => {}
        }
        false
    }

    fn handle_chat_key(&mut self, key: KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Char(c) if !ctrl && !alt && !c.is_control() => {
                if !self.query_input.is_empty() || !c.is_whitespace() {
                    self.query_input.push(c);
                }
            }
            KeyCode::Backspace => {
                self.query_input.pop();
            }
            KeyCode::Enter => self.submit_query(),
            KeyCode::Esc => {
                self.screen = Screen::Menu;
                self.error = None;
            }
            KeyCode::Up => self.chat_scroll = self.chat_scroll.saturating_add(1),
            KeyCode::Down => self.chat_scroll = self.chat_scroll.saturating_sub(1),
            KeyCode::PageUp => self.chat_scroll = self.chat_scroll.saturating_add(8),
            KeyCode::PageDown => self.chat_scroll = self.chat_scroll.saturating_sub(8),
            _ => {}
        }
        false
    }

    fn handle_models_key(&mut self, key: KeyEvent) -> bool {
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                let len = PROVIDERS.len();
                self.provider_selected = (self.provider_selected + len - 1) % len;
            }
            KeyCode::Down | KeyCode::Char('j') => {
                self.provider_selected = (self.provider_selected + 1) % PROVIDERS.len();
            }
            KeyCode::Enter => {
                self.pending_provider = Some(PROVIDERS[self.provider_selected].to_string());
                self.key_input.clear();
                self.error = None;
                self.screen = Screen::KeyInput;
            }
            KeyCode::Esc => {
                self.screen = Screen::Menu;
                self.error = None;
            }
            _ => {}
        }
        false
    }

    fn handle_key_input_key(&mut self, key: KeyEvent) -> bool {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        match key.code {
            KeyCode::Char(c) if !ctrl && !alt && !c.is_control() => self.key_input.push(c),
            KeyCode::Backspace => {
                self.key_input.pop();
            }
            KeyCode::Enter => self.save_model(),
            KeyCode::Esc => {
                self.key_input.clear();
                self.pending_provider = None;
                self.error = None;
                self.screen = Screen::Models;
            }
            _ => {}
        }
        false
    }

    fn start_indexing(&mut self, purpose: LoadingPurpose) {
        self.loading_purpose = purpose;
        self.screen = Screen::Loading;
        self.busy = Some(Busy {
            label: format!("Reading {}", self.docs_path.display()),
            ratio: Some(0.0),
        });
        self.error = None;
        self.status = None;

        if self
            .worker_tx
            .send(WorkerCmd::BuildIndex {
                path: self.docs_path.clone(),
            })
            .is_err()
        {
            self.busy = None;
            self.screen = Screen::Menu;
            self.error = Some("Background worker is not running.".into());
        }
    }

    fn submit_query(&mut self) {
        let query = self.query_input.trim().to_string();
        if query.is_empty() {
            self.error = Some("Type a question first.".into());
            return;
        }
        if self.busy.is_some() {
            return;
        }
        if self.router.is_none() {
            self.error = Some("No API key configured. Use Add / switch model.".into());
            return;
        }
        if self.chunks.is_empty() {
            self.error =
                Some("Knowledge index is empty. Update knowledge.md then run Update knowledge.".into());
            return;
        }

        let request_id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1);
        self.pending_ask = Some(PendingAsk {
            request_id,
            question: query.clone(),
            sources: Vec::new(),
        });
        self.busy = Some(Busy {
            label: "Encoding query...".into(),
            ratio: None,
        });
        self.query_input.clear();
        self.error = None;
        self.status = None;

        if self
            .worker_tx
            .send(WorkerCmd::EncodeQuery { request_id, query })
            .is_err()
        {
            self.pending_ask = None;
            self.busy = None;
            self.error = Some("Background worker is not running.".into());
        }
    }

    fn generate_answer(
        &mut self,
        pending: PendingAsk,
        vector: Vec<f32>,
        handle: &Handle,
        event_tx: &Sender<AppEvent>,
    ) {
        if self.chunks.is_empty() {
            self.busy = None;
            self.error =
                Some("Knowledge index is empty. Update knowledge.md then run Update knowledge.".into());
            return;
        }

        let hits = top_k(&vector, &self.chunks, TOP_K);
        if hits.is_empty() {
            self.busy = None;
            self.error = Some("No relevant chunks found in the knowledge index.".into());
            return;
        }

        let Some(router) = self.router.clone() else {
            self.busy = None;
            self.error = Some("No API key configured. Use Add / switch model.".into());
            return;
        };

        let prompt = build_rag_prompt(&pending.question, &hits, &self.chunks);
        let sources = format_sources(&hits, &self.chunks);
        let question = pending.question.clone();
        let tx = event_tx.clone();
        handle.spawn(async move {
            let result = router
                .generate(SYSTEM_PROMPT, &prompt)
                .await
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::LlmResult { question, result });
        });

        self.pending_ask = Some(PendingAsk {
            request_id: pending.request_id,
            question: pending.question,
            sources,
        });
        self.busy = Some(Busy {
            label: "Generating answer...".into(),
            ratio: None,
        });
    }

    fn save_model(&mut self) {
        let Some(provider) = self.pending_provider.clone() else {
            self.screen = Screen::Menu;
            return;
        };
        let entered = self.key_input.trim().to_string();
        let key = if entered.is_empty() {
            config::load_api_key(&self.config_path, &provider)
        } else {
            Some(entered)
        };
        let Some(key) = key else {
            self.error = Some(format!("Enter an API key for {provider}."));
            return;
        };

        match config::update_env(&self.config_path, &provider, &key) {
            Ok(()) => match LlmRouter::from_config(&provider, &key) {
                Ok(router) => {
                    self.router = Some(router);
                    self.provider = provider.to_string();
                    if let Some(i) = PROVIDERS.iter().position(|p| *p == provider) {
                        self.configured[i] = true;
                    }
                    self.status = Some(format!("Model set to {provider}. Key saved to .env."));
                    self.error = None;
                    self.key_input.clear();
                    self.pending_provider = None;
                    self.screen = Screen::Menu;
                }
                Err(e) => {
                    self.error = Some(format!("Failed to configure {provider}: {e}"));
                }
            },
            Err(e) => {
                self.error = Some(format!("Failed to save .env: {e}"));
            }
        }
    }
}

fn format_sources(hits: &[Hit], chunks: &[Chunk]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, hit) in hits.iter().enumerate() {
        let Some(chunk) = chunks.iter().find(|c| c.id == hit.id) else {
            continue;
        };
        let collapsed = chunk.text.split_whitespace().collect::<Vec<_>>().join(" ");
        let preview = truncate_chars(&collapsed, 90);
        out.push(format!(
            "[{}] chunk #{} (score {:.3}): {}",
            i + 1,
            hit.id,
            hit.score,
            preview
        ));
    }
    out
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn chunk(id: usize, text: &str) -> Chunk {
        Chunk {
            id,
            text: text.to_string(),
            vector: Vec::new(),
        }
    }

    #[test]
    fn format_sources_keeps_rank_order_and_skips_missing() {
        let chunks = vec![chunk(0, "first text"), chunk(2, "  second   text  ")];
        let hits = vec![
            Hit { id: 2, score: 0.9 },
            Hit { id: 99, score: 0.8 },
            Hit { id: 0, score: 0.7 },
        ];
        let sources = format_sources(&hits, &chunks);
        assert_eq!(sources.len(), 2);
        assert!(sources[0].starts_with("[1] chunk #2 (score 0.900): second text"));
        assert!(sources[1].starts_with("[3] chunk #0 (score 0.700): first text"));
    }

    #[test]
    fn truncate_chars_is_char_boundary_safe() {
        assert_eq!(truncate_chars("日本語", 2), "日本…");
        assert_eq!(truncate_chars("short", 10), "short");
    }

    #[test]
    fn app_defaults_to_deepseek_without_env_file() {
        let (tx, _rx) = mpsc::channel();
        let missing = std::env::temp_dir().join(format!(
            "nautix_missing_{}.env",
            std::process::id()
        ));
        let app = App::new(missing, PathBuf::from("knowledge.md"), tx);
        assert_eq!(app.provider, "deepseek");
        assert!(app.router.is_none());
        assert_eq!(app.screen, Screen::Loading);
        assert_eq!(app.configured, [false, false, false]);
        assert!(app.busy.is_some());
    }
}

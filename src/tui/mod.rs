pub mod app;
pub mod ui;
pub mod worker;

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

use anyhow::Context;
use crossterm::event::{self, Event, KeyEventKind};
use ratatui::DefaultTerminal;
use tokio::runtime::Handle;

use app::App;
use worker::AppEvent;

pub fn run() -> anyhow::Result<()> {
    let env_path = PathBuf::from(".env");
    let docs_path = PathBuf::from(
        std::env::var("DOCS_PATH").unwrap_or_else(|_| "knowledge.md".to_string()),
    );

    let (event_tx, event_rx) = mpsc::channel::<AppEvent>();
    let worker_tx = worker::spawn(event_tx.clone());
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("failed to start async runtime")?;
    let handle = runtime.handle().clone();

    let mut app = App::new(env_path, docs_path, worker_tx);
    let mut terminal = ratatui::init();
    let result = event_loop(&mut terminal, &mut app, &event_rx, &handle, &event_tx);
    ratatui::restore();

    drop(app);
    drop(event_tx);
    drop(handle);
    drop(runtime);
    result
}

fn event_loop(
    terminal: &mut DefaultTerminal,
    app: &mut App,
    event_rx: &Receiver<AppEvent>,
    handle: &Handle,
    event_tx: &Sender<AppEvent>,
) -> anyhow::Result<()> {
    loop {
        while let Ok(event) = event_rx.try_recv() {
            app.handle_event(event, handle, event_tx);
        }

        app.tick();
        terminal.draw(|frame| ui::draw(frame, app))?;

        if event::poll(Duration::from_millis(50)).context("failed to poll terminal events")? {
            let event = event::read().context("failed to read terminal event")?;
            if let Event::Key(key) = event
                && key.kind == KeyEventKind::Press
                && app.handle_key(key)
            {
                break;
            }
        }
    }
    Ok(())
}

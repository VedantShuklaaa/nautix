use ratatui::Frame;
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, Paragraph, Wrap};

use crate::llm::router::PROVIDERS;
use crate::tui::app::{App, MENU_OPTIONS, Screen, TOP_K};

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

fn spinner(tick: usize) -> &'static str {
    SPINNER[tick % SPINNER.len()]
}

pub fn draw(frame: &mut Frame, app: &App) {
    let area = frame.area();
    let [header_area, body_area, footer_area] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(2),
    ])
    .areas(area);

    draw_header(frame, header_area, app);

    match app.screen {
        Screen::Menu => draw_menu(frame, body_area, app),
        Screen::Chat => draw_chat(frame, body_area, app),
        Screen::Models => draw_models(frame, body_area, app),
        Screen::KeyInput => draw_key_input(frame, body_area, app),
        Screen::Status => draw_status(frame, body_area, app),
        Screen::Loading => draw_loading(frame, body_area, app),
    }

    draw_footer(frame, footer_area, app);
}

fn draw_header(frame: &mut Frame, area: ratatui::layout::Rect, app: &App) {
    let line = Line::from(vec![
        Span::styled(
            " Nautix ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!(
            "  RAG over your knowledge  ·  provider: {}  ·  chunks: {}",
            app.provider,
            app.chunks.len()
        )),
    ]);
    frame.render_widget(Paragraph::new(line), area);
}

fn draw_menu(frame: &mut Frame, area: ratatui::layout::Rect, app: &App) {
    let mut lines: Vec<Line> = Vec::new();
    for (i, option) in MENU_OPTIONS.iter().enumerate() {
        if i == app.menu_selected {
            lines.push(Line::from(vec![
                Span::styled("> ", Style::default().fg(Color::Cyan)),
                Span::styled(
                    *option,
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
        } else {
            lines.push(Line::from(format!("  {option}")));
        }
    }
    lines.push(Line::from(""));
    lines.push(Line::from(format!(
        "  Knowledge: {}  ·  top-k: {}",
        app.docs_path.display(),
        TOP_K
    )));
    lines.push(Line::from(format!(
        "  API key: {}  ·  env file: {}",
        if app.router.is_some() {
            "configured"
        } else {
            "not configured"
        },
        app.config_path.display()
    )));

    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Main menu ")
        .title_style(Style::default().add_modifier(Modifier::BOLD));
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn draw_chat(frame: &mut Frame, area: ratatui::layout::Rect, app: &App) {
    let [transcript_area, input_area] =
        Layout::vertical([Constraint::Min(1), Constraint::Length(3)]).areas(area);

    let transcript = transcript_text(app);
    let inner_width = transcript_area.width.saturating_sub(2).max(1) as usize;
    let inner_height = transcript_area.height.saturating_sub(2) as usize;
    let total_lines = wrapped_line_count(&transcript, inner_width);
    let max_scroll = total_lines.saturating_sub(inner_height);
    let offset = max_scroll.saturating_sub(app.chat_scroll as usize);

    let transcript_widget = Paragraph::new(transcript)
        .block(Block::default().borders(Borders::ALL).title(" Chat "))
        .wrap(Wrap { trim: false })
        .scroll((offset.min(u16::MAX as usize) as u16, 0));
    frame.render_widget(transcript_widget, transcript_area);

    let input_title = if app.busy.is_some() {
        " Ask a question (waiting...) "
    } else {
        " Ask a question "
    };
    let cursor = if app.busy.is_none() { "▌" } else { "" };
    let input = Line::from(vec![
        Span::styled("> ", Style::default().fg(Color::Cyan)),
        Span::raw(format!("{}{}", app.query_input, cursor)),
    ]);
    let input_widget = Paragraph::new(input).block(
        Block::default()
            .borders(Borders::ALL)
            .title(input_title)
            .title_style(Style::default().add_modifier(Modifier::BOLD)),
    );
    frame.render_widget(input_widget, input_area);
}

fn draw_models(frame: &mut Frame, area: ratatui::layout::Rect, app: &App) {
    let mut lines = vec![Line::from(
        "Select a provider. Configured providers keep their stored key unless you enter a new one.",
    )];
    lines.push(Line::from(""));
    for (i, provider) in PROVIDERS.iter().enumerate() {
        let selected = i == app.provider_selected;
        let key_status = if app.configured[i] {
            "key configured"
        } else {
            "no key"
        };
        let current = if *provider == app.provider {
            " · current"
        } else {
            ""
        };
        let text = format!("{provider:<10} [{key_status}]{current}");
        if selected {
            lines.push(Line::from(vec![
                Span::styled("> ", Style::default().fg(Color::Cyan)),
                Span::styled(
                    text,
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
        } else {
            lines.push(Line::from(format!("  {text}")));
        }
    }
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Add / switch model ")
        .title_style(Style::default().add_modifier(Modifier::BOLD));
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn draw_key_input(frame: &mut Frame, area: ratatui::layout::Rect, app: &App) {
    let provider = app.key_target_provider();
    let has_existing = PROVIDERS
        .iter()
        .position(|p| *p == provider)
        .is_some_and(|i| app.configured[i]);
    let masked = "•".repeat(app.key_input.chars().count());
    let shown = if masked.is_empty() {
        "(type API key)".to_string()
    } else {
        masked
    };

    let mut lines = vec![
        Line::from(format!("Provider: {provider}")),
        Line::from(""),
        if has_existing {
            Line::from("An existing key is stored. Leave blank to keep it, or type a new key.")
        } else {
            Line::from("This key will be saved to .env (gitignored, chmod 600).")
        },
        Line::from(""),
        Line::from(vec![
            Span::styled("Key: ", Style::default().add_modifier(Modifier::BOLD)),
            Span::raw(shown),
            Span::styled("▌", Style::default().fg(Color::Cyan)),
        ]),
    ];
    if !has_existing {
        lines.push(Line::from(""));
        lines.push(Line::from("The key is masked in the terminal and is not logged."));
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .title(" API key ")
        .title_style(Style::default().add_modifier(Modifier::BOLD));
    frame.render_widget(Paragraph::new(lines).block(block).wrap(Wrap { trim: false }), area);
}

fn draw_status(frame: &mut Frame, area: ratatui::layout::Rect, app: &App) {
    let mut lines = vec![
        Line::from(format!("Provider: {}", app.provider)),
        Line::from(format!(
            "Model router: {}",
            if app.router.is_some() {
                "ready"
            } else {
                "not configured"
            }
        )),
        Line::from(format!(
            "Stored keys: {}",
            PROVIDERS
                .iter()
                .enumerate()
                .map(|(i, p)| format!("{p}={}", if app.configured[i] { "yes" } else { "no" }))
                .collect::<Vec<_>>()
                .join(", ")
        )),
        Line::from(format!("Env file: {}", app.config_path.display())),
        Line::from(format!("Knowledge file: {}", app.docs_path.display())),
        Line::from(format!("Indexed chunks: {}", app.chunks.len())),
        Line::from(format!("Top-k: {}", TOP_K)),
        Line::from(format!("Chat turns: {}", app.chat.len())),
    ];
    if let Some(busy) = &app.busy {
        lines.push(Line::from(format!(
            "Busy: {} {}",
            spinner(app.spinner_tick),
            busy.label
        )));
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Status ")
        .title_style(Style::default().add_modifier(Modifier::BOLD));
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

fn draw_loading(frame: &mut Frame, area: ratatui::layout::Rect, app: &App) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Working ")
        .title_style(Style::default().add_modifier(Modifier::BOLD));

    let inner = block.inner(area);
    frame.render_widget(block, area);

    let busy = app.busy.as_ref();
    let label = busy.map(|b| b.label.as_str()).unwrap_or("Working...");
    let ratio = busy.and_then(|b| b.ratio);

    let [label_area, gauge_area] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Min(1),
    ])
    .areas(inner);

    let label_line = Line::from(vec![
        Span::styled(
            format!("{} ", spinner(app.spinner_tick)),
            Style::default().fg(Color::Cyan),
        ),
        Span::styled(label.to_string(), Style::default().add_modifier(Modifier::BOLD)),
    ]);
    frame.render_widget(Paragraph::new(label_line), label_area);

    if let Some(ratio) = ratio {
        let percent = (ratio.clamp(0.0, 1.0) * 100.0).round() as u16;
        let gauge = Gauge::default()
            .label(format!("{percent}%"))
            .ratio(ratio.clamp(0.0, 1.0))
            .gauge_style(Style::default().fg(Color::Cyan).bg(Color::DarkGray));
        let gauge_area = ratatui::layout::Rect {
            height: gauge_area.height.min(3),
            ..gauge_area
        };
        frame.render_widget(gauge, gauge_area);
    } else {
        frame.render_widget(
            Paragraph::new("Please wait...").centered(),
            gauge_area,
        );
    }
}

fn draw_footer(frame: &mut Frame, area: ratatui::layout::Rect, app: &App) {
    let status_line = if let Some(error) = &app.error {
        Line::from(Span::styled(
            format!(" Error: {error}"),
            Style::default().fg(Color::Red),
        ))
    } else if let Some(status) = &app.status {
        Line::from(Span::styled(
            format!(" {status}"),
            Style::default().fg(Color::Green),
        ))
    } else {
        Line::from("")
    };
    let help = match app.screen {
        Screen::Menu => " ↑/↓ or j/k: select · Enter: open · q: quit · Ctrl+C: quit",
        Screen::Chat => {
            " Type a question · Enter: send · ↑/↓ PgUp/PgDn: scroll · Esc: menu · Ctrl+C: quit"
        }
        Screen::Models => " ↑/↓ or j/k: select · Enter: choose · Esc: back",
        Screen::KeyInput => " Type API key (masked) · Enter: save to .env · Esc: back",
        Screen::Status => " Esc: back",
        Screen::Loading => " Please wait · Ctrl+C: quit",
    };
    let lines = vec![
        status_line,
        Line::from(Span::styled(
            help,
            Style::default().fg(Color::DarkGray),
        )),
    ];
    frame.render_widget(Paragraph::new(lines), area);
}

fn transcript_text(app: &App) -> String {
    let mut out = String::new();
    if app.chat.is_empty() && app.busy.is_none() {
        out.push_str("Ask a question about your indexed knowledge.\n");
        out.push_str(&format!("Knowledge file: {}\n", app.docs_path.display()));
    }
    for entry in &app.chat {
        out.push_str(&format!("You: {}\n\nAssistant: {}\n", entry.question, entry.answer));
        if !entry.sources.is_empty() {
            out.push_str("\nSources:\n");
            for source in &entry.sources {
                out.push_str(&format!("  {source}\n"));
            }
        }
        out.push_str("\n────────────────────────────────────────\n");
    }
    if let Some(busy) = &app.busy {
        if !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        out.push_str(&format!(
            "{} {}\n",
            spinner(app.spinner_tick),
            busy.label
        ));
    }
    out
}

fn wrapped_line_count(text: &str, width: usize) -> usize {
    let width = width.max(1);
    text.lines()
        .map(|line| line.chars().count().div_ceil(width).max(1))
        .sum()
}

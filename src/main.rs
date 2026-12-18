pub mod config;
pub mod encoder;
pub mod index;
pub mod llm;
pub mod tui;
pub mod utils;

fn main() -> anyhow::Result<()> {
    tui::run()
}

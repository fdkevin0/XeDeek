//! Interactive terminal workbench (`xedeek tui`) built with `ratatui` + `crossterm`.
//!
//! Enforces `#![forbid(unsafe_code)]`, installs an RAII terminal guard + panic hook so raw mode
//! and the alternate screen are always restored, and routes tracing logs to an in-memory ring
//! buffer (`L` / `Ctrl+L` overlay) so stdout/stderr never corrupt the terminal UI.

mod client;
mod markdown;
mod params;
mod state;
mod view;

use std::io::{self, IsTerminal, Stdout, Write};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use crossterm::event::{
    DisableBracketedPaste, EnableBracketedPaste, Event as CrosstermEvent, EventStream, KeyEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use futures_util::StreamExt;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;
use tokio::sync::mpsc::{self, UnboundedSender};
use tokio::time::MissedTickBehavior;
use tokio_util::sync::CancellationToken;
use tracing_subscriber::fmt::MakeWriter;
use tracing_subscriber::EnvFilter;
use xedeek_core::XdgPaths;

use crate::cli::TuiArgs;

use self::client::TuiClient;
use self::state::{AppState, TuiEffect, TuiEvent};
use self::view::draw_ui;

/// `MakeWriter` forwarding `tracing` output into the TUI's in-memory event ring buffer.
#[derive(Clone)]
struct TuiLogMakeWriter {
    tx: UnboundedSender<TuiEvent>,
}

struct TuiLogWriter {
    tx: UnboundedSender<TuiEvent>,
    buf: Vec<u8>,
}

impl<'a> MakeWriter<'a> for TuiLogMakeWriter {
    type Writer = TuiLogWriter;

    fn make_writer(&'a self) -> Self::Writer {
        TuiLogWriter {
            tx: self.tx.clone(),
            buf: Vec::with_capacity(128),
        }
    }
}

impl Write for TuiLogWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for TuiLogWriter {
    fn drop(&mut self) {
        if self.buf.is_empty() {
            return;
        }
        let text = String::from_utf8_lossy(&self.buf);
        for line in text.lines() {
            let trimmed = line.trim_end();
            if !trimmed.is_empty() {
                let _ = self.tx.send(TuiEvent::LogLine(trimmed.to_owned()));
            }
        }
    }
}

fn init_tui_tracing(tx: UnboundedSender<TuiEvent>) {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("xedeek_cli=info,xedeek_server=info,warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_ansi(false)
        .with_target(false)
        .with_writer(TuiLogMakeWriter { tx })
        .try_init();
}

/// RAII terminal guard guaranteeing alternate-screen exit and raw-mode restoration on drop or panic.
struct TerminalGuard {
    terminal: Terminal<CrosstermBackend<Stdout>>,
}

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode().context("failed to enable terminal raw mode")?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableBracketedPaste)
            .context("failed to enter alternate screen")?;
        let backend = CrosstermBackend::new(stdout);
        let mut terminal = Terminal::new(backend).context("failed to initialize ratatui")?;
        terminal.clear().context("failed to clear terminal")?;
        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(
            self.terminal.backend_mut(),
            DisableBracketedPaste,
            LeaveAlternateScreen
        );
        let _ = self.terminal.show_cursor();
    }
}

fn install_panic_restore_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let _ = disable_raw_mode();
        let mut stdout = io::stdout();
        let _ = execute!(stdout, DisableBracketedPaste, LeaveAlternateScreen);
        prev(info);
    }));
}

/// Launches the interactive `xedeek tui` workbench.
pub async fn run_tui(args: &TuiArgs, xdg: &XdgPaths) -> Result<()> {
    if !io::stdout().is_terminal() || !io::stdin().is_terminal() {
        bail!("`xedeek tui` requires an interactive terminal (TTY)");
    }

    let client = TuiClient::from_config(args.base_url.as_deref(), xdg)?;
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<TuiEvent>();
    init_tui_tracing(ev_tx.clone());
    install_panic_restore_hook();

    let mut guard = TerminalGuard::enter()?;
    let mut app = AppState::new(client.base_url.clone(), args.model.clone());
    let mut active_stream_cancel: Option<CancellationToken> = None;

    // Immediate initial telemetry refresh (+ optional --model switch if explicitly requested).
    spawn_telemetry_poll(client.clone(), ev_tx.clone());
    if let Some(ref model_id) = args.model {
        let initial_effects = app.update(TuiEvent::LogLine(format!(
            "Target model override: {model_id}"
        )));
        dispatch_effects(initial_effects, &client, &ev_tx, &mut active_stream_cancel);
    }

    let mut term_events = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_secs(1));
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);

    loop {
        guard
            .terminal
            .draw(|f| draw_ui(f, &mut app))
            .context("failed to draw TUI frame")?;

        if app.should_quit() {
            break;
        }

        tokio::select! {
            maybe_ct = term_events.next() => {
                let Some(ct_res) = maybe_ct else {
                    break;
                };
                match ct_res {
                    Ok(CrosstermEvent::Key(key)) if key.kind == KeyEventKind::Press => {
                        let effects = app.update(TuiEvent::Key(key));
                        dispatch_effects(effects, &client, &ev_tx, &mut active_stream_cancel);
                    }
                    Ok(CrosstermEvent::Paste(text)) => {
                        let effects = app.update(TuiEvent::Paste(text));
                        dispatch_effects(effects, &client, &ev_tx, &mut active_stream_cancel);
                    }
                    Ok(_) => {}
                    Err(err) => {
                        let _ = app.update(TuiEvent::LogLine(format!("ERROR terminal: {err}")));
                    }
                }
            }
            maybe_ev = ev_rx.recv() => {
                let Some(ev) = maybe_ev else {
                    break;
                };
                if matches!(ev, TuiEvent::StreamFinished { .. } | TuiEvent::StreamFailed(_)) {
                    active_stream_cancel = None;
                }
                let effects = app.update(ev);
                dispatch_effects(effects, &client, &ev_tx, &mut active_stream_cancel);
            }
            _ = tick.tick() => {
                spawn_telemetry_poll(client.clone(), ev_tx.clone());
            }
        }
    }

    if let Some(token) = active_stream_cancel.take() {
        token.cancel();
    }
    Ok(())
}

fn spawn_telemetry_poll(client: TuiClient, tx: UnboundedSender<TuiEvent>) {
    tokio::spawn(async move {
        let (snapshot, models, warnings) = client.poll_telemetry().await;
        for warning in warnings {
            let _ = tx.send(TuiEvent::LogLine(warning));
        }
        let _ = tx.send(TuiEvent::Telemetry { snapshot, models });
    });
}

fn dispatch_effects(
    effects: Vec<TuiEffect>,
    client: &TuiClient,
    tx: &UnboundedSender<TuiEvent>,
    active_stream_cancel: &mut Option<CancellationToken>,
) {
    for effect in effects {
        match effect {
            TuiEffect::SendChat(payload) => {
                if let Some(prev) = active_stream_cancel.take() {
                    prev.cancel();
                }
                let token = CancellationToken::new();
                *active_stream_cancel = Some(token.clone());
                let c = client.clone();
                let tx_c = tx.clone();
                tokio::spawn(async move {
                    c.stream_chat(payload, token, tx_c).await;
                });
            }
            TuiEffect::CancelStream => {
                if let Some(token) = active_stream_cancel.take() {
                    token.cancel();
                }
            }
            TuiEffect::SaveModelSpec {
                model_id,
                spec,
                reload,
            } => {
                let c = client.clone();
                let tx_c = tx.clone();
                tokio::spawn(async move {
                    c.save_model_spec(model_id, spec, reload, tx_c).await;
                });
            }
            TuiEffect::SwitchModel { model_id } => {
                let c = client.clone();
                let tx_c = tx.clone();
                tokio::spawn(async move {
                    c.switch_model(model_id, tx_c).await;
                });
            }
            TuiEffect::SetDefaultModel { model_id } => {
                let c = client.clone();
                let tx_c = tx.clone();
                tokio::spawn(async move {
                    c.set_default_model(model_id, tx_c).await;
                });
            }
            TuiEffect::UnregisterModel { model_id } => {
                let c = client.clone();
                let tx_c = tx.clone();
                tokio::spawn(async move {
                    c.unregister_model(model_id, tx_c).await;
                });
            }
            TuiEffect::PullModel { repo_id, alias } => {
                client.spawn_pull(repo_id, alias, tx.clone());
            }
            TuiEffect::SaveTranscript { path, markdown } => {
                TuiClient::save_transcript(path, &markdown, tx);
            }
            TuiEffect::RefreshNow => {
                spawn_telemetry_poll(client.clone(), tx.clone());
            }
        }
    }
}

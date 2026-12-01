//! Entry point for the Echora Update Service Temporal worker and queue-config CLI.

use anyhow::bail;
use common::{CommonSettings, init_telemetry};
use mimalloc::MiMalloc;
use tokio::signal::unix::{Signal, SignalKind, signal};
use update_service::{UpdateServiceSettings, configure_provider_queues, run_workers};

/// Uses mimalloc for worker task and payload allocations.
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

/// Runs the Update Service workers or executes the one-shot `configure-queues` subcommand.
///
/// # Errors
///
/// Returns an error when CLI arguments, configuration, telemetry, Temporal connection,
/// queue configuration, worker initialization, or worker execution fails.
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let run_configure_queues = match args.as_slice() {
        [] => false,
        [command] if command == "configure-queues" => true,
        _ => bail!(
            "unexpected command-line arguments {args:?}; usage: update_service [configure-queues]"
        ),
    };

    let common_settings = CommonSettings::from_env()?;
    let _telemetry_guard = init_telemetry("update-service", &common_settings)?;
    let settings = UpdateServiceSettings::from_env()?;

    if run_configure_queues {
        let _configured = configure_provider_queues(&settings).await?;
        return Ok(());
    }

    let interrupt_signal = signal(SignalKind::interrupt())?;
    let terminate_signal = signal(SignalKind::terminate())?;

    run_workers(
        &settings,
        &common_settings,
        wait_for_shutdown(interrupt_signal, terminate_signal),
    )
    .await
}

/// Waits until the process receives `SIGINT` or `SIGTERM`.
async fn wait_for_shutdown(mut interrupt_signal: Signal, mut terminate_signal: Signal) {
    tokio::select! {
        _ = interrupt_signal.recv() => {}
        _ = terminate_signal.recv() => {}
    }
}

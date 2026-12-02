//! Entry point for the Echora Update Service Temporal worker and queue-config CLI.

use std::io::Write as _;

use anyhow::bail;
use common::{CommonSettings, init_telemetry};
use mimalloc::MiMalloc;
use tokio::signal::unix::{Signal, SignalKind, signal};
use update_service::{
    QueueConfigSettings, UpdateServiceSettings, configure_provider_queues, run_workers,
};

/// Uses mimalloc for worker task and payload allocations.
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

/// Concise CLI usage message printed for `-h`/`--help` and argument errors.
const CLI_USAGE: &str = "usage: update_service [configure-queues | --help]";

enum CliAction {
    RunWorkers,
    ConfigureQueues,
    ShowHelp,
}

/// Runs the Update Service workers or executes the one-shot `configure-queues` subcommand.
///
/// # Errors
///
/// Returns an error when CLI arguments, configuration, telemetry, Temporal connection,
/// queue configuration, worker initialization, or worker execution fails.
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let command_args: Vec<String> = std::env::args().skip(1).collect();
    let cli_action = match command_args.as_slice() {
        [] => CliAction::RunWorkers,
        [subcommand] if subcommand == "configure-queues" => CliAction::ConfigureQueues,
        [help_flag] if help_flag == "-h" || help_flag == "--help" => CliAction::ShowHelp,
        _ => bail!("unexpected command-line arguments {command_args:?}; {CLI_USAGE}"),
    };

    match cli_action {
        CliAction::ShowHelp => {
            let mut stdout = std::io::stdout().lock();
            writeln!(
                stdout,
                "{CLI_USAGE}\n\n\
                 Subcommands:\n  \
                 (default)          Start Update Service Temporal workers\n  \
                 configure-queues   Apply per-provider activity queue RPS limits in Temporal"
            )?;
            Ok(())
        }
        CliAction::ConfigureQueues => {
            let common_settings = CommonSettings::from_env()?;
            let _telemetry_guard = init_telemetry("update-service", &common_settings)?;
            let queue_settings = QueueConfigSettings::from_env()?;
            let _configured_queues = configure_provider_queues(&queue_settings).await?;
            Ok(())
        }
        CliAction::RunWorkers => {
            let common_settings = CommonSettings::from_env()?;
            let _telemetry_guard = init_telemetry("update-service", &common_settings)?;
            let worker_settings = UpdateServiceSettings::from_env()?;
            let interrupt_signal = signal(SignalKind::interrupt())?;
            let terminate_signal = signal(SignalKind::terminate())?;

            run_workers(
                &worker_settings,
                &common_settings,
                wait_for_shutdown(interrupt_signal, terminate_signal),
            )
            .await
        }
    }
}

/// Waits until the process receives `SIGINT` or `SIGTERM`.
async fn wait_for_shutdown(mut interrupt_signal: Signal, mut terminate_signal: Signal) {
    tokio::select! {
        _ = interrupt_signal.recv() => {}
        _ = terminate_signal.recv() => {}
    }
}

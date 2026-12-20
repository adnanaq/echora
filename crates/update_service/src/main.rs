//! Entry point for the Echora Update Service Temporal worker and queue-config CLI.

use std::io::Write as _;

use anyhow::bail;
use common::{CommonSettings, init_telemetry};
use mimalloc::MiMalloc;
use tokio::signal::unix::{Signal, SignalKind, signal};
use update_service::{
    QueueConfigSettings, UpdateServiceSettings, configure_provider_queues, run_workers,
    start_seed_load,
};

/// Uses mimalloc for worker task and payload allocations.
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

/// Concise CLI usage message printed for `-h`/`--help` and argument errors.
const CLI_USAGE: &str =
    "usage: update_service [configure-queues | start-seed-load <seed-key> <seed-sha256> | --help]";

enum CliAction {
    RunWorkers,
    ConfigureQueues,
    StartSeedLoad {
        seed_key: String,
        seed_sha256: String,
    },
    ShowHelp,
}

/// Parses process CLI arguments into a [`CliAction`].
fn parse_cli_action(command_args: &[String]) -> anyhow::Result<CliAction> {
    match command_args {
        [] => Ok(CliAction::RunWorkers),
        [subcommand] if subcommand == "configure-queues" => Ok(CliAction::ConfigureQueues),
        [subcommand, seed_key, seed_sha256] if subcommand == "start-seed-load" => {
            Ok(CliAction::StartSeedLoad {
                seed_key: seed_key.clone(),
                seed_sha256: seed_sha256.clone(),
            })
        }
        [help_flag] if help_flag == "-h" || help_flag == "--help" => Ok(CliAction::ShowHelp),
        _ => bail!("unexpected command-line arguments {command_args:?}; {CLI_USAGE}"),
    }
}

/// Runs the Update Service workers or executes an operator CLI subcommand.
///
/// # Errors
///
/// Returns an error when CLI arguments, configuration, telemetry, Temporal connection,
/// queue configuration, seed load start, worker initialization, or worker execution fails.
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let command_args: Vec<String> = std::env::args().skip(1).collect();
    let cli_action = parse_cli_action(&command_args)?;

    if matches!(cli_action, CliAction::ShowHelp) {
        let mut stdout = std::io::stdout().lock();
        writeln!(
            stdout,
            "{CLI_USAGE}\n\n\
             Subcommands:\n  \
             (default)                              Start Update Service Temporal workers\n  \
             configure-queues                       Apply per-provider activity queue RPS limits in Temporal\n  \
             start-seed-load <seed-key> <sha256>    Start LoadSeedReleaseWorkflow (refuses if already running)"
        )?;
        return Ok(());
    }

    let common_settings = CommonSettings::from_env()?;
    let _telemetry_guard = init_telemetry(update_service::SERVICE_NAME, &common_settings)?;
    match cli_action {
        CliAction::ShowHelp => unreachable!(),
        CliAction::ConfigureQueues => {
            let queue_settings = QueueConfigSettings::from_env()?;
            let _configured_queues = configure_provider_queues(&queue_settings).await?;
            Ok(())
        }
        CliAction::StartSeedLoad {
            seed_key,
            seed_sha256,
        } => {
            let queue_settings = QueueConfigSettings::from_env()?;
            let run_id = start_seed_load(&queue_settings, seed_key, seed_sha256).await?;
            let mut stdout = std::io::stdout().lock();
            writeln!(stdout, "{run_id}")?;
            Ok(())
        }
        CliAction::RunWorkers => {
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

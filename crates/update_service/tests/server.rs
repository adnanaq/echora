//! Tests that run the `update_service` binary against a local Temporal dev server.

mod support;

use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context as _, bail, ensure};
use support::{complete_refresh_workflow, find_free_port, start_mock_grpc_server};
use temporal_workflows::testing::start_local_environment;
use temporal_workflows::{DEFAULT_TEMPORAL_NAMESPACE, SECONDS_PER_DAY};
use temporalio_client::tonic::Request;
use temporalio_common::protos::temporal::api::enums::v1::TaskQueueType;
use temporalio_common::protos::temporal::api::taskqueue::v1::TaskQueue;
use temporalio_common::protos::temporal::api::workflowservice::v1::DescribeTaskQueueRequest;
use temporalio_sdk::testing::{LocalServer, WorkflowEnvironment};
use uuid::Uuid;

const PROCESS_WAIT: Duration = Duration::from_secs(30);
const POLL_INTERVAL: Duration = Duration::from_millis(100);
const MAX_PORT_BIND_ATTEMPTS: usize = 3;

/// Starts a local Temporal dev server on an ephemeral port, retrying if another parallel
/// test grabs the chosen port before Temporal binds it.
async fn start_local_environment_on_free_port()
-> anyhow::Result<(WorkflowEnvironment<LocalServer>, String)> {
    let mut last_error = None;
    for _ in 0..MAX_PORT_BIND_ATTEMPTS {
        let port = find_free_port()?;
        match start_local_environment(Some(port)).await {
            Ok(environment) => return Ok((environment, format!("127.0.0.1:{port}"))),
            Err(error) => last_error = Some(error),
        }
    }
    Err(anyhow::anyhow!(
        "failed to start local Temporal dev server after {MAX_PORT_BIND_ATTEMPTS} attempts: \
         {last_error:?}"
    ))
}

struct WorkerProcess {
    child: Child,
}

impl Drop for WorkerProcess {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn start_worker_process(extra_vars: &[(&str, &str)]) -> anyhow::Result<WorkerProcess> {
    start_update_service_process(&[], extra_vars)
}

fn start_update_service_process(
    args: &[&str],
    extra_vars: &[(&str, &str)],
) -> anyhow::Result<WorkerProcess> {
    let missing_config_file = Path::new(env!("CARGO_TARGET_TMPDIR")).join("missing-temporal.toml");
    let mut command = Command::new(env!("CARGO_BIN_EXE_update_service"));
    command
        .args(args)
        .env_clear()
        .env("TEMPORAL_CONFIG_FILE", missing_config_file)
        .env("OTEL_ENABLED", "false")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Ok(profile_file) = std::env::var("LLVM_PROFILE_FILE") {
        command.env("LLVM_PROFILE_FILE", profile_file);
    }
    for (key, value) in extra_vars {
        command.env(key, value);
    }
    let child = command.spawn().context("start update_service")?;
    Ok(WorkerProcess { child })
}

async fn wait_for_exit(worker: &mut Child) -> anyhow::Result<ExitStatus> {
    let deadline = Instant::now() + PROCESS_WAIT;
    loop {
        if let Some(exit_status) = worker.try_wait()? {
            return Ok(exit_status);
        }
        if Instant::now() >= deadline {
            worker.kill()?;
            worker.wait()?;
            bail!("update_service did not exit within {PROCESS_WAIT:?}");
        }
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

fn read_stdout(worker: &mut Child) -> anyhow::Result<String> {
    let mut stdout_text = String::new();
    if let Some(mut stdout) = worker.stdout.take() {
        std::io::Read::read_to_string(&mut stdout, &mut stdout_text)?;
    }
    Ok(stdout_text)
}

fn read_stderr(worker: &mut Child) -> anyhow::Result<String> {
    let mut stderr_text = String::new();
    if let Some(mut stderr) = worker.stderr.take() {
        std::io::Read::read_to_string(&mut stderr, &mut stderr_text)?;
    }
    Ok(stderr_text)
}

fn send_signal(worker: &Child, signal_name: &str) -> anyhow::Result<()> {
    let kill_status = Command::new("kill")
        .args(["-s", signal_name, &worker.id().to_string()])
        .status()
        .context("run kill")?;
    ensure!(kill_status.success(), "kill -s {signal_name} failed");
    Ok(())
}

#[tokio::test]
async fn update_service_each_shutdown_signal_drains_workers_and_exits_zero() -> anyhow::Result<()> {
    let (environment, address) = start_local_environment_on_free_port().await?;
    let grpc_endpoint = start_mock_grpc_server().await?;
    for signal_name in ["TERM", "INT"] {
        let mut worker = start_worker_process(&[
            ("TEMPORAL_ADDRESS", address.as_str()),
            ("POSTGRES_SERVICE_ADDRESS", grpc_endpoint.as_str()),
            ("ENRICHMENT_SERVICE_ADDRESS", grpc_endpoint.as_str()),
        ])?;
        complete_refresh_workflow(environment.client(), Uuid::now_v7(), PROCESS_WAIT).await?;

        send_signal(&worker.child, signal_name)?;
        let exit_status = wait_for_exit(&mut worker.child).await?;
        let stderr_text = read_stderr(&mut worker.child)?;
        ensure!(
            exit_status.success(),
            "SIG{signal_name} exit {exit_status}: {stderr_text}"
        );
    }
    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn update_service_unreachable_server_exits_nonzero() -> anyhow::Result<()> {
    let mut worker = start_worker_process(&[("TEMPORAL_ADDRESS", "127.0.0.1:1")])?;
    let exit_status = wait_for_exit(&mut worker.child).await?;
    let stderr_text = read_stderr(&mut worker.child)?;
    ensure!(!exit_status.success());
    ensure!(
        stderr_text.contains("failed to connect to Temporal"),
        "{stderr_text}"
    );
    Ok(())
}

#[tokio::test]
async fn update_service_invalid_versioning_setting_exits_nonzero() -> anyhow::Result<()> {
    let mut worker = start_worker_process(&[("WORKER_VERSIONING_BEHAVIOR", "maybe")])?;
    let exit_status = wait_for_exit(&mut worker.child).await?;
    let stderr_text = read_stderr(&mut worker.child)?;
    ensure!(!exit_status.success());
    ensure!(
        stderr_text.contains("WORKER_VERSIONING_BEHAVIOR"),
        "{stderr_text}"
    );
    Ok(())
}

#[tokio::test]
async fn update_service_configure_queues_subcommand_applies_limits_and_exits_zero()
-> anyhow::Result<()> {
    let (environment, address) = start_local_environment_on_free_port().await?;
    let mut process = start_update_service_process(
        &["configure-queues"],
        &[
            ("TEMPORAL_ADDRESS", address.as_str()),
            ("ANIDB_DAILY_BUDGET", "180"),
            // Worker-only settings must not break configure-queues.
            ("WORKER_VERSIONING_BEHAVIOR", "pinned"),
            ("POSTGRES_SERVICE_ADDRESS", "ftp://invalid/path"),
        ],
    )?;
    let exit_status = wait_for_exit(&mut process.child).await?;
    let stderr_text = read_stderr(&mut process.child)?;
    ensure!(
        exit_status.success(),
        "configure-queues exit {exit_status}: {stderr_text}"
    );

    let described_queue = environment
        .client()
        .connection()
        .workflow_service()
        .describe_task_queue(Request::new(DescribeTaskQueueRequest {
            namespace: DEFAULT_TEMPORAL_NAMESPACE.to_owned(),
            task_queue: Some(TaskQueue {
                name: "provider-anidb".to_owned(),
                ..TaskQueue::default()
            }),
            task_queue_type: i32::from(TaskQueueType::Activity),
            report_config: true,
            ..DescribeTaskQueueRequest::default()
        }))
        .await?
        .into_inner();
    let stored_rps = described_queue
        .config
        .and_then(|queue_config| queue_config.queue_rate_limit)
        .and_then(|rate_limit_config| rate_limit_config.rate_limit)
        .map(|rate_limit| rate_limit.requests_per_second)
        .context("DescribeTaskQueue must report provider-anidb rate limit")?;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "comparing against Temporal RateLimit f32 proto using SECONDS_PER_DAY"
    )]
    let expected_rps = (180.0_f64 / (SECONDS_PER_DAY as f64)) as f32;
    ensure!(
        (stored_rps - expected_rps).abs() < 1e-6,
        "provider-anidb stored {stored_rps}, expected {expected_rps}"
    );

    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn update_service_help_flag_prints_usage_and_exits_zero() -> anyhow::Result<()> {
    for flag in ["-h", "--help"] {
        let mut process = start_update_service_process(&[flag], &[])?;
        let exit_status = wait_for_exit(&mut process.child).await?;
        let stdout_text = read_stdout(&mut process.child)?;
        let stderr_text = read_stderr(&mut process.child)?;
        ensure!(
            exit_status.success(),
            "{flag} exit {exit_status}: {stderr_text}"
        );
        ensure!(
            stdout_text.contains(
                "usage: update_service [configure-queues | start-seed-load <seed-key> <seed-sha256> | --help]"
            ),
            "{stdout_text}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn update_service_start_seed_load_subcommand_starts_one_load() -> anyhow::Result<()> {
    let (environment, address) = start_local_environment_on_free_port().await?;
    let seed_sha256 = "0".repeat(64);
    let load_args = ["start-seed-load", "cleaned_seed.jsonl", &seed_sha256];
    let load_vars = [("TEMPORAL_ADDRESS", address.as_str())];

    let mut first_load = start_update_service_process(&load_args, &load_vars)?;
    let first_status = wait_for_exit(&mut first_load.child).await?;
    ensure!(
        first_status.success(),
        "first load exit {first_status}: {}",
        read_stderr(&mut first_load.child)?
    );

    let mut second_load = start_update_service_process(&load_args, &load_vars)?;
    let second_status = wait_for_exit(&mut second_load.child).await?;
    let second_stderr = read_stderr(&mut second_load.child)?;
    ensure!(!second_status.success());
    ensure!(second_stderr.contains("already running"), "{second_stderr}");

    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn update_service_configure_queues_missing_namespace_exits_nonzero() -> anyhow::Result<()> {
    let (environment, address) = start_local_environment_on_free_port().await?;
    let mut process = start_update_service_process(
        &["configure-queues"],
        &[
            ("TEMPORAL_ADDRESS", address.as_str()),
            ("TEMPORAL_NAMESPACE", "missing-namespace"),
        ],
    )?;
    let exit_status = wait_for_exit(&mut process.child).await?;
    let stderr_text = read_stderr(&mut process.child)?;
    ensure!(!exit_status.success());
    ensure!(
        stderr_text.contains("Temporal namespace missing-namespace is not available"),
        "{stderr_text}"
    );
    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn update_service_unknown_cli_arg_exits_nonzero() -> anyhow::Result<()> {
    for command_args in [
        &["unknown-subcommand"][..],
        &["configure-queues", "extra"][..],
        &["start-seed-load", "cleaned_seed.jsonl"][..],
    ] {
        let mut process = start_update_service_process(command_args, &[])?;
        let exit_status = wait_for_exit(&mut process.child).await?;
        let stderr_text = read_stderr(&mut process.child)?;
        ensure!(!exit_status.success());
        ensure!(
            stderr_text.contains(
                "usage: update_service [configure-queues | start-seed-load <seed-key> <seed-sha256> | --help]"
            ),
            "{stderr_text}"
        );
    }
    Ok(())
}

//! Integration tests that run the `postgres_service` binary against PostgreSQL.
//!
//! Each test hands the binary its own throwaway database, which `sqlx::test` creates
//! and drops, so the binary's startup migrations never touch a shared database.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

use echora_protos::postgres_service_proto::v1::LoadAnimeRequest;
use echora_protos::postgres_service_proto::v1::postgres_service_client::PostgresServiceClient;
use event_bus::{EventBus, EventStream, delete_streams, read_nats_test_url};
use sqlx::ConnectOptions as _;
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use tonic::Code;
use tonic::transport::Endpoint;
use uuid::Uuid;

/// Longest wait for the server to start or stop before the test fails.
///
/// Startup runs the migrations, which takes a few seconds on a fresh database.
const SERVER_WAIT: Duration = Duration::from_secs(60);

/// Pause between checks while waiting on the server.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

fn find_free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("reserve a local port")
        .port()
}

/// Builds the URL of the test's own throwaway database, credentials included.
fn build_database_url(connect_options: &PgConnectOptions) -> String {
    connect_options.to_url_lossy().to_string()
}

fn start_server(port: u16, database_url: Option<&str>, host: &str) -> Child {
    start_server_with_settings(
        port,
        database_url,
        host,
        &[("NATS_URL", &read_nats_test_url())],
    )
}

/// Starts the server with the test settings, then each of `settings` as `(name, value)`.
fn start_server_with_settings(
    port: u16,
    database_url: Option<&str>,
    host: &str,
    settings: &[(&str, &str)],
) -> Child {
    build_server_command(port, database_url, host, settings)
        .spawn()
        .expect("start postgres_service")
}

fn build_server_command(
    port: u16,
    database_url: Option<&str>,
    host: &str,
    settings: &[(&str, &str)],
) -> Command {
    let mut server_command = Command::new(env!("CARGO_BIN_EXE_postgres_service"));
    server_command
        .env("POSTGRES_SERVICE_HOST", host)
        .env("POSTGRES_SERVICE_PORT", port.to_string())
        .env("OTEL_ENABLED", "false")
        .env_remove("DATABASE_URL")
        .envs(settings.iter().copied());
    if let Some(url) = database_url {
        server_command.env("DATABASE_URL", url);
    }
    server_command
}

fn wait_until_listening(server: &mut Child, port: u16) {
    let deadline = Instant::now() + SERVER_WAIT;
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(
            server.try_wait().expect("check the server").is_none(),
            "postgres_service exited before listening"
        );
        assert!(Instant::now() < deadline, "postgres_service did not start");
        sleep(POLL_INTERVAL);
    }
}

fn wait_for_exit(server: &mut Child) -> ExitStatus {
    let deadline = Instant::now() + SERVER_WAIT;
    loop {
        if let Some(exit_status) = server.try_wait().expect("check the server") {
            return exit_status;
        }
        assert!(Instant::now() < deadline, "postgres_service did not stop");
        sleep(POLL_INTERVAL);
    }
}

async fn delete_event_streams(nats_url: &str) {
    let event_bus = EventBus::connect(nats_url, "postgres-service-tests")
        .await
        .expect("connect to the test NATS");
    delete_streams(event_bus.jetstream())
        .await
        .expect("delete the streams left by an earlier test");
}

async fn wait_for_event_streams(nats_url: &str) {
    let event_bus = EventBus::connect(nats_url, "postgres-service-tests")
        .await
        .expect("connect to the test NATS");
    let deadline = Instant::now() + SERVER_WAIT;
    for event_stream in EventStream::ALL {
        while event_bus
            .jetstream()
            .get_stream(event_stream.name())
            .await
            .is_err()
        {
            assert!(
                Instant::now() < deadline,
                "postgres_service did not create {event_stream}"
            );
            tokio::time::sleep(POLL_INTERVAL).await;
        }
    }
}

fn send_signal(server: &Child, signal_name: &str) {
    let kill_status = Command::new("kill")
        .args(["-s", signal_name, &server.id().to_string()])
        .status()
        .expect("run kill");
    assert!(kill_status.success(), "kill -s {signal_name} failed");
}

#[sqlx::test(migrations = false)]
async fn postgres_service_shutdown_signal_stops_server_cleanly(
    _pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let database_url = build_database_url(&connect_options);
    for signal_name in ["TERM", "INT"] {
        let port = find_free_port();
        let mut server = start_server(port, Some(&database_url), "127.0.0.1");
        wait_until_listening(&mut server, port);

        send_signal(&server, signal_name);
        let exit_status = wait_for_exit(&mut server);

        assert!(
            exit_status.success(),
            "SIG{signal_name} exit: {exit_status}"
        );
    }
}

#[sqlx::test(migrations = false)]
async fn postgres_service_invalid_startup_settings_exit_with_error(
    _pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let database_url = build_database_url(&connect_options);
    let mut missing_database = start_server(find_free_port(), None, "127.0.0.1");
    let mut invalid_host = start_server(find_free_port(), Some(&database_url), "not-an-ip");

    let missing_database_status = wait_for_exit(&mut missing_database);
    let invalid_host_status = wait_for_exit(&mut invalid_host);

    assert!(!missing_database_status.success());
    assert!(!invalid_host_status.success());
}

#[sqlx::test(migrations = false)]
async fn postgres_service_startup_creates_streams_on_nats(
    _pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let database_url = build_database_url(&connect_options);
    let nats_url = read_nats_test_url();
    delete_event_streams(&nats_url).await;
    let port = find_free_port();
    let mut server = start_server(port, Some(&database_url), "127.0.0.1");
    wait_until_listening(&mut server, port);

    wait_for_event_streams(&nats_url).await;

    send_signal(&server, "TERM");
    assert!(wait_for_exit(&mut server).success());
}

#[sqlx::test(migrations = false)]
async fn postgres_service_unreachable_nats_still_serves(
    _pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let database_url = build_database_url(&connect_options);
    let port = find_free_port();
    let mut server = start_server_with_settings(
        port,
        Some(&database_url),
        "127.0.0.1",
        &[("NATS_URL", "nats://127.0.0.1:1")],
    );

    wait_until_listening(&mut server, port);

    send_signal(&server, "TERM");
    assert!(wait_for_exit(&mut server).success());
}

#[sqlx::test(migrations = false)]
async fn postgres_service_invalid_nats_settings_exit_with_error(
    _pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let database_url = build_database_url(&connect_options);
    let nats_test_url = read_nats_test_url();
    for invalid_settings in [
        [
            ("NATS_URL", "nats://bad host:4222"),
            ("NATS_STREAM_REPLICAS", "1"),
        ],
        [("NATS_URL", ""), ("NATS_STREAM_REPLICAS", "1")],
        [
            ("NATS_URL", nats_test_url.as_str()),
            ("NATS_STREAM_REPLICAS", "6"),
        ],
    ] {
        let mut server = start_server_with_settings(
            find_free_port(),
            Some(&database_url),
            "127.0.0.1",
            &invalid_settings,
        );

        assert!(
            !wait_for_exit(&mut server).success(),
            "{invalid_settings:?} must stop the server"
        );
    }
}

#[sqlx::test(migrations = false)]
async fn postgres_service_database_failure_logs_real_error_and_returns_fixed_message(
    pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let port = find_free_port();
    let mut server = build_server_command(
        port,
        Some(&build_database_url(&connect_options)),
        "127.0.0.1",
        &[
            ("NATS_URL", &read_nats_test_url()),
            ("RUST_BACKTRACE", "1"),
            ("LOG_LEVEL", "ERROR"),
            ("OTEL_ENABLE_LOGGING", "true"),
        ],
    )
    .env_remove("RUST_LOG")
    .stdout(Stdio::piped())
    .spawn()
    .expect("start postgres_service");
    wait_until_listening(&mut server, port);
    let server_channel = Endpoint::from_shared(format!("http://127.0.0.1:{port}"))
        .expect("build the server address")
        .connect()
        .await
        .expect("connect to postgres_service");
    let mut client = PostgresServiceClient::new(server_channel);
    let load_request = LoadAnimeRequest {
        anime_id: Uuid::now_v7().to_string(),
    };

    let missing_work = client
        .load_anime(load_request.clone())
        .await
        .expect_err("the work does not exist");
    let pool = pool_options
        .connect_with(connect_options)
        .await
        .expect("connect to the test database");
    sqlx::query("DROP TABLE anime CASCADE")
        .execute(&pool)
        .await
        .expect("drop the anime table");
    let database_failure = client
        .load_anime(load_request)
        .await
        .expect_err("the anime table is gone");

    send_signal(&server, "TERM");
    // The client answers the server's request to disconnect only while the runtime is free.
    let server_output = tokio::task::spawn_blocking(move || server.wait_with_output())
        .await
        .expect("wait for the server")
        .expect("read the server's log lines");
    let error_lines: Vec<serde_json::Value> = String::from_utf8(server_output.stdout)
        .expect("log lines are UTF-8")
        .lines()
        .map(|log_line| serde_json::from_str(log_line).expect("a log line is JSON"))
        .filter(|log_line: &serde_json::Value| log_line["level"] == "ERROR")
        .collect();

    assert_eq!(missing_work.code(), Code::NotFound);
    assert!(missing_work.message().starts_with("record not found"));
    assert!(!missing_work.message().contains("backtrace"));
    assert_eq!(database_failure.code(), Code::Internal);
    assert_eq!(database_failure.message(), "internal database error");
    let [error_line] = error_lines.as_slice() else {
        panic!("expected one error line, found {error_lines:?}");
    };
    let logged_error = error_line["fields"]["error.message"]
        .as_str()
        .expect("the error line holds the error");
    assert!(logged_error.contains("relation \"anime\" does not exist"));
    assert!(logged_error.contains("backtrace:"));
    assert_eq!(
        error_line["span"]["rpc.method"],
        "postgres_service.v1.PostgresService/LoadAnime"
    );
}

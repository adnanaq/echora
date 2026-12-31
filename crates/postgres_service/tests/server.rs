//! Integration tests that run the `postgres_service` binary against PostgreSQL.
//!
//! Each test hands the binary its own throwaway database, which `sqlx::test` creates
//! and drops, so the binary's startup migrations never touch a shared database.

#![expect(
    clippy::expect_used,
    reason = "a failed setup step stops the test, as a test's own expect does"
)]

use std::ffi::OsStr;
use std::io::Read as _;
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::os::unix::ffi::OsStrExt as _;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

use echora_protos::postgres_service_proto::v1::postgres_service_client::PostgresServiceClient;
use echora_protos::postgres_service_proto::v1::{LoadAnimeRequest, LoadAnimeResponse};
use event_bus::{EventBus, EventStream, delete_streams, read_nats_test_url};
use postgres_db::{LOCK_TIMEOUT, insert_test_outbox_row, read_outbox_row_state};
use sqlx::postgres::{PgConnectOptions, PgPoolOptions};
use sqlx::{ConnectOptions as _, PgPool};
use tokio::net::TcpSocket;
use tokio::sync::Mutex;
use tokio::task::JoinSet;
use tonic::codegen::http::uri::PathAndQuery;
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Request, Streaming};
use tonic_health::pb::health_check_response::ServingStatus;
use tonic_health::pb::health_client::HealthClient;
use tonic_health::pb::{HealthCheckRequest, HealthCheckResponse};
use tonic_prost::ProstCodec;
use url::Url;
use uuid::Uuid;

/// Longest wait for the server to start or stop before the test fails.
///
/// Startup runs the migrations, which takes a few seconds on a fresh database.
const SERVER_WAIT: Duration = Duration::from_secs(60);

/// Time the server gives a request that brings no limit of its own.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(20);

/// Longest a wait may run past its limit before the test counts the limit as missed.
const LIMIT_TOLERANCE: Duration = Duration::from_secs(3);

/// Shortest time the Update Service waits for a call before it gives up.
const SHORTEST_CALLER_LIMIT: Duration = Duration::from_secs(30);

/// Pause between checks while waiting on the server.
const POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Names the server reports its health under, the empty one standing for the whole server.
const HEALTH_SERVICE_NAMES: [&str; 2] = ["", "postgres_service.v1.PostgresService"];

/// Held by a test that deletes the shared NATS streams or needs them to stay.
static NATS_STREAMS: Mutex<()> = Mutex::const_new(());

/// A running server, killed when a failed step ends the test before the server's own exit.
struct ServerProcess {
    child: Child,
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Reserves a local port for a server until the returned socket is dropped.
///
/// The socket shares its address and never listens, so the server can still take the port, and
/// connecting fails until it does. A listener would not do. A process that another test starts
/// inherits it for a moment, and it would answer in place of the server.
fn reserve_port() -> (TcpSocket, u16) {
    let port_socket = TcpSocket::new_v4().expect("create a socket");
    port_socket
        .set_reuseaddr(true)
        .expect("share the socket's address");
    port_socket
        .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
        .expect("reserve a local port");
    let port = port_socket
        .local_addr()
        .expect("read the reserved port")
        .port();
    (port_socket, port)
}

/// Builds the URL of the test's own throwaway database, credentials included.
fn build_database_url(connect_options: &PgConnectOptions) -> String {
    connect_options.to_url_lossy().to_string()
}

fn start_server(port: u16, database_url: Option<&str>, host: &str) -> ServerProcess {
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
) -> ServerProcess {
    let child = build_server_command(port, database_url, host, settings)
        .spawn()
        .expect("start postgres_service");
    ServerProcess { child }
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
        .env_remove("DATABASE_DIRECT_URL")
        .envs(settings.iter().copied());
    if let Some(url) = database_url {
        server_command.env("DATABASE_URL", url);
    }
    server_command
}

fn wait_until_listening(server: &mut ServerProcess, port: u16) {
    let deadline = Instant::now() + SERVER_WAIT;
    while TcpStream::connect(("127.0.0.1", port)).is_err() {
        assert!(
            server.child.try_wait().expect("check the server").is_none(),
            "postgres_service exited before listening"
        );
        assert!(Instant::now() < deadline, "postgres_service did not start");
        sleep(POLL_INTERVAL);
    }
}

async fn connect_channel(port: u16) -> Channel {
    Endpoint::from_shared(format!("http://127.0.0.1:{port}"))
        .expect("build the server address")
        .connect()
        .await
        .expect("connect to postgres_service")
}

fn build_health_request(service_name: &str) -> HealthCheckRequest {
    HealthCheckRequest {
        service: service_name.to_owned(),
    }
}

/// Reads the next status of a health watch, or `None` once the server ended the watch.
async fn read_watched_status(
    health_watch: &mut Streaming<HealthCheckResponse>,
) -> Option<ServingStatus> {
    tokio::time::timeout(LIMIT_TOLERANCE, health_watch.message())
        .await
        .expect("the server updates or ends the watch")
        .expect("the watch ends without an error")
        .map(|health_response| health_response.status())
}

/// Waits until `request_count` statements of the server wait for a lock.
async fn wait_for_blocked_statements(pool: &PgPool, request_count: usize) {
    let deadline = Instant::now() + SERVER_WAIT;
    loop {
        let blocked_statements: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM pg_stat_activity
             WHERE datname = current_database() AND wait_event_type = 'Lock'",
        )
        .fetch_one(pool)
        .await
        .expect("count the blocked statements");
        if usize::try_from(blocked_statements) == Ok(request_count) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "{blocked_statements} of {request_count} statements are blocked"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

fn assert_ended_at_limit(elapsed: Duration, limit: Duration) {
    assert!(
        (limit..limit + LIMIT_TOLERANCE).contains(&elapsed),
        "expected an end at {limit:?}, took {elapsed:?}"
    );
}

async fn insert_updated_event(pool: &PgPool) -> Uuid {
    insert_test_outbox_row(pool, "anime.updated", &[0x0a, 0x01], None)
        .await
        .expect("insert an outbox row")
}

async fn wait_for_published_row(pool: &PgPool, outbox_id: Uuid) {
    let deadline = Instant::now() + SERVER_WAIT;
    while !read_outbox_row_state(pool, outbox_id)
        .await
        .expect("read the outbox row")
        .is_published
    {
        assert!(Instant::now() < deadline, "the relay published nothing");
        tokio::time::sleep(POLL_INTERVAL).await;
    }
}

fn wait_for_exit(server: &mut ServerProcess) -> ExitStatus {
    let deadline = Instant::now() + SERVER_WAIT;
    loop {
        if let Some(exit_status) = server.child.try_wait().expect("check the server") {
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

fn send_signal(server: &ServerProcess, signal_name: &str) {
    let kill_status = Command::new("kill")
        .args(["-s", signal_name, &server.child.id().to_string()])
        .status()
        .expect("run kill");
    assert!(kill_status.success(), "kill -s {signal_name} failed");
}

#[sqlx::test(migrations = false)]
async fn postgres_service_health_check_reports_serving_for_known_names(
    _pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let (_port_socket, port) = reserve_port();
    let mut server = start_server(
        port,
        Some(&build_database_url(&connect_options)),
        "127.0.0.1",
    );
    wait_until_listening(&mut server, port);
    let mut health_client = HealthClient::new(connect_channel(port).await);

    for service_name in HEALTH_SERVICE_NAMES {
        let health_response = health_client
            .check(build_health_request(service_name))
            .await
            .expect("the name is registered")
            .into_inner();
        assert_eq!(
            health_response.status(),
            ServingStatus::Serving,
            "{service_name:?}"
        );
    }
    let unknown_name = health_client
        .check(build_health_request("unknown.Service"))
        .await
        .expect_err("the name is not registered");
    assert_eq!(unknown_name.code(), Code::NotFound);
}

#[sqlx::test(migrations = false)]
async fn postgres_service_shutdown_signal_ends_health_watches_and_finishes_requests(
    pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let database_url = build_database_url(&connect_options);
    let pool = pool_options
        .connect_with(connect_options)
        .await
        .expect("connect to the test database");
    for signal_name in ["TERM", "INT"] {
        let (_port_socket, port) = reserve_port();
        let mut server = start_server(port, Some(&database_url), "127.0.0.1");
        wait_until_listening(&mut server, port);
        let mut health_client = HealthClient::new(connect_channel(port).await);
        let mut health_watches = Vec::with_capacity(HEALTH_SERVICE_NAMES.len());
        for service_name in HEALTH_SERVICE_NAMES {
            let mut health_watch = health_client
                .watch(build_health_request(service_name))
                .await
                .expect("the name is registered")
                .into_inner();
            assert_eq!(
                read_watched_status(&mut health_watch).await,
                Some(ServingStatus::Serving),
                "{service_name:?} before SIG{signal_name}"
            );
            health_watches.push((service_name, health_watch));
        }
        let mut client = PostgresServiceClient::new(connect_channel(port).await);
        let mut lock_holder = pool.begin().await.expect("begin");
        sqlx::query("LOCK TABLE anime IN ACCESS EXCLUSIVE MODE")
            .execute(&mut *lock_holder)
            .await
            .expect("lock the anime table");
        let running_request = tokio::spawn(async move {
            client
                .load_anime(LoadAnimeRequest {
                    anime_id: Uuid::now_v7().to_string(),
                })
                .await
        });
        wait_for_blocked_statements(&pool, 1).await;

        send_signal(&server, signal_name);

        for (service_name, health_watch) in &mut health_watches {
            assert_eq!(
                read_watched_status(health_watch).await,
                Some(ServingStatus::NotServing),
                "{service_name:?} after SIG{signal_name}"
            );
            assert_eq!(
                read_watched_status(health_watch).await,
                None,
                "the {service_name:?} watch must end after SIG{signal_name}"
            );
        }
        assert!(
            !running_request.is_finished(),
            "the request must still run while the server reports NOT_SERVING"
        );
        lock_holder.rollback().await.expect("release the lock");
        let finished_request = running_request
            .await
            .expect("wait for the request")
            .expect_err("the work does not exist");
        // The watching client stays connected, as a load balancer would.
        let exit_status = tokio::task::spawn_blocking(move || wait_for_exit(&mut server))
            .await
            .expect("wait for the server");

        assert_eq!(finished_request.code(), Code::NotFound);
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
    let (_port_socket, port) = reserve_port();
    let mut missing_database = start_server(port, None, "127.0.0.1");
    let mut invalid_host = start_server(port, Some(&database_url), "not-an-ip");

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
    let _streams_guard = NATS_STREAMS.lock().await;
    delete_event_streams(&nats_url).await;
    let (_port_socket, port) = reserve_port();
    let mut server = start_server(port, Some(&database_url), "127.0.0.1");
    wait_until_listening(&mut server, port);

    wait_for_event_streams(&nats_url).await;

    send_signal(&server, "TERM");
    assert!(wait_for_exit(&mut server).success());
}

#[sqlx::test(migrations = false)]
async fn postgres_service_direct_database_url_serves_migrations_and_relay(
    pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    // Migrations and the relay's claims fail on this address, so they must use the direct one.
    let mut request_url = Url::parse(&build_database_url(&connect_options)).expect("parse the URL");
    let mut direct_url = request_url.clone();
    request_url
        .query_pairs_mut()
        .append_pair("application_name", "requests")
        .append_pair("options", "-c default_transaction_read_only=on");
    direct_url
        .query_pairs_mut()
        .append_pair("application_name", "direct");
    let _streams_guard = NATS_STREAMS.lock().await;
    let (_port_socket, port) = reserve_port();
    let mut server = start_server_with_settings(
        port,
        Some(request_url.as_str()),
        "127.0.0.1",
        &[
            ("NATS_URL", &read_nats_test_url()),
            ("DATABASE_DIRECT_URL", direct_url.as_str()),
        ],
    );
    wait_until_listening(&mut server, port);
    let pool = pool_options
        .connect_with(connect_options)
        .await
        .expect("connect to the test database");

    let outbox_id = insert_updated_event(&pool).await;
    wait_for_published_row(&pool, outbox_id).await;
    let sessions: Vec<(String, i64)> = sqlx::query_as(
        "SELECT application_name, count(*) FROM pg_stat_activity
         WHERE datname = current_database() AND application_name IN ('requests', 'direct')
         GROUP BY application_name ORDER BY application_name",
    )
    .fetch_all(&pool)
    .await
    .expect("read the server's sessions");

    send_signal(&server, "TERM");
    assert!(wait_for_exit(&mut server).success());
    assert_eq!(
        sessions,
        [("direct".to_owned(), 2), ("requests".to_owned(), 1)]
    );
}

#[sqlx::test(migrations = false)]
async fn postgres_service_invalid_direct_database_url_exits_with_error(
    _pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let database_url = build_database_url(&connect_options);
    for (direct_url, expected_error) in [
        (
            OsStr::from_bytes(b"\xff"),
            "invalid environment variable DATABASE_DIRECT_URL",
        ),
        (OsStr::new("not a url"), "relative URL without a base"),
        (OsStr::new(""), "relative URL without a base"),
    ] {
        let (_port_socket, port) = reserve_port();
        let child = build_server_command(port, Some(&database_url), "127.0.0.1", &[])
            .env("DATABASE_DIRECT_URL", direct_url)
            .stderr(Stdio::piped())
            .spawn()
            .expect("start postgres_service");
        let mut server = ServerProcess { child };

        assert!(!wait_for_exit(&mut server).success());
        let mut error_output = String::new();
        server
            .child
            .stderr
            .take()
            .expect("stderr is piped")
            .read_to_string(&mut error_output)
            .expect("read the server's errors");
        assert!(error_output.contains(expected_error), "{error_output}");
        assert!(
            error_output.contains("DATABASE_DIRECT_URL"),
            "{error_output}"
        );
    }
}

#[sqlx::test(migrations = false)]
async fn postgres_service_unreachable_nats_still_serves(
    _pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let database_url = build_database_url(&connect_options);
    let (_port_socket, port) = reserve_port();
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
        let (_port_socket, port) = reserve_port();
        let mut server =
            start_server_with_settings(port, Some(&database_url), "127.0.0.1", &invalid_settings);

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
    let (_port_socket, port) = reserve_port();
    let child = build_server_command(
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
    let mut server = ServerProcess { child };
    wait_until_listening(&mut server, port);
    let mut client = PostgresServiceClient::new(connect_channel(port).await);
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
    let server_output = tokio::task::spawn_blocking(move || {
        let server_stdout = server.child.stdout.take().expect("stdout is piped");
        std::io::read_to_string(server_stdout)
    })
    .await
    .expect("wait for the server")
    .expect("read the server's log lines");
    let error_lines: Vec<serde_json::Value> = server_output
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

#[sqlx::test(migrations = false)]
async fn postgres_service_unfinished_request_ends_at_request_timeout(
    _pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let database_url = build_database_url(&connect_options);
    let (_port_socket, port) = reserve_port();
    let mut server = start_server(port, Some(&database_url), "127.0.0.1");
    wait_until_listening(&mut server, port);
    let server_channel = connect_channel(port).await;
    let mut unfinished_client = tonic::client::Grpc::new(server_channel.clone());
    unfinished_client.ready().await.expect("connection ready");
    let started_at = Instant::now();

    // The request's message never arrives, so only the server's own limit can end the call.
    let unfinished_request = unfinished_client
        .client_streaming::<_, LoadAnimeRequest, LoadAnimeResponse, _>(
            Request::new(futures::stream::pending()),
            PathAndQuery::from_static("/postgres_service.v1.PostgresService/LoadAnime"),
            ProstCodec::default(),
        );
    let expired_request = tokio::time::timeout(SHORTEST_CALLER_LIMIT, unfinished_request)
        .await
        .expect("the server ends the request before its caller gives up")
        .expect_err("the request never finished");
    let elapsed = started_at.elapsed();
    let later_request = PostgresServiceClient::new(server_channel)
        .load_anime(LoadAnimeRequest {
            anime_id: Uuid::now_v7().to_string(),
        })
        .await
        .expect_err("the work does not exist");

    send_signal(&server, "TERM");
    let exit_status = tokio::task::spawn_blocking(move || wait_for_exit(&mut server))
        .await
        .expect("wait for the server");

    assert_eq!(expired_request.code(), Code::Cancelled);
    assert_eq!(expired_request.message(), "Timeout expired");
    assert_ended_at_limit(elapsed, REQUEST_TIMEOUT);
    assert_eq!(later_request.code(), Code::NotFound);
    assert!(exit_status.success());
}

#[sqlx::test(migrations = false)]
async fn postgres_service_shorter_caller_limit_ends_call_and_statement_at_lock_timeout(
    pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    let caller_limit = Duration::from_secs(1);
    let database_url = build_database_url(&connect_options);
    let (_port_socket, port) = reserve_port();
    let mut server = start_server(port, Some(&database_url), "127.0.0.1");
    wait_until_listening(&mut server, port);
    let mut client = PostgresServiceClient::new(connect_channel(port).await);
    let load_request = LoadAnimeRequest {
        anime_id: Uuid::now_v7().to_string(),
    };
    let mut limited_request = Request::new(load_request.clone());
    limited_request.set_timeout(caller_limit);
    let pool = pool_options
        .connect_with(connect_options)
        .await
        .expect("connect to the test database");
    let mut lock_holder = pool.begin().await.expect("begin");
    sqlx::query("LOCK TABLE anime IN ACCESS EXCLUSIVE MODE")
        .execute(&mut *lock_holder)
        .await
        .expect("lock the anime table");
    let started_at = Instant::now();

    let expired_request = client
        .load_anime(limited_request)
        .await
        .expect_err("the anime table is locked");
    let call_elapsed = started_at.elapsed();
    wait_for_blocked_statements(&pool, 1).await;
    wait_for_blocked_statements(&pool, 0).await;
    let statement_elapsed = started_at.elapsed();
    lock_holder.rollback().await.expect("release the lock");
    let later_request = client
        .load_anime(load_request)
        .await
        .expect_err("the work does not exist");

    send_signal(&server, "TERM");
    let exit_status = tokio::task::spawn_blocking(move || wait_for_exit(&mut server))
        .await
        .expect("wait for the server");

    assert_eq!(expired_request.code(), Code::Cancelled);
    assert_ended_at_limit(call_elapsed, caller_limit);
    assert_ended_at_limit(statement_elapsed, LOCK_TIMEOUT);
    assert_eq!(later_request.code(), Code::NotFound);
    assert!(exit_status.success());
}

#[sqlx::test(migrations = false)]
async fn postgres_service_blocked_requests_keep_relay_publishing_then_recover(
    pool_options: PgPoolOptions,
    connect_options: PgConnectOptions,
) {
    const REQUEST_CONNECTIONS: usize = 10;
    let _streams_guard = NATS_STREAMS.lock().await;
    let database_url = build_database_url(&connect_options);
    let (_port_socket, port) = reserve_port();
    let mut server = start_server(port, Some(&database_url), "127.0.0.1");
    wait_until_listening(&mut server, port);
    wait_for_event_streams(&read_nats_test_url()).await;
    let client = PostgresServiceClient::new(connect_channel(port).await);
    let load_request = LoadAnimeRequest {
        anime_id: Uuid::now_v7().to_string(),
    };
    let pool = pool_options
        .connect_with(connect_options)
        .await
        .expect("connect to the test database");
    // The relay pauses while NATS is still connecting, so it must be running before the block.
    let first_outbox_id = insert_updated_event(&pool).await;
    wait_for_published_row(&pool, first_outbox_id).await;
    let mut lock_holder = pool.begin().await.expect("begin");
    sqlx::query("LOCK TABLE anime IN ACCESS EXCLUSIVE MODE")
        .execute(&mut *lock_holder)
        .await
        .expect("lock the anime table");

    let mut blocked_requests = JoinSet::new();
    for _ in 0..REQUEST_CONNECTIONS {
        let mut blocked_client = client.clone();
        let blocked_request = load_request.clone();
        blocked_requests.spawn(async move { blocked_client.load_anime(blocked_request).await });
    }
    wait_for_blocked_statements(&pool, REQUEST_CONNECTIONS).await;
    let outbox_id = insert_updated_event(&pool).await;
    wait_for_published_row(&pool, outbox_id).await;
    let requests_done_before_publish = blocked_requests.try_join_next().is_some();
    let blocked_outcomes = blocked_requests.join_all().await;
    lock_holder.rollback().await.expect("release the lock");
    let later_request = client
        .clone()
        .load_anime(load_request)
        .await
        .expect_err("the work does not exist");

    send_signal(&server, "TERM");
    let exit_status = tokio::task::spawn_blocking(move || {
        drop(client);
        wait_for_exit(&mut server)
    })
    .await
    .expect("wait for the server");

    assert!(
        !requests_done_before_publish,
        "the row must be published while every request connection is blocked"
    );
    assert_eq!(blocked_outcomes.len(), REQUEST_CONNECTIONS);
    for blocked_outcome in blocked_outcomes {
        let lock_failure = blocked_outcome.expect_err("the lock wait ends at its limit");
        assert_eq!(lock_failure.code(), Code::Unavailable);
        assert_eq!(
            lock_failure.message(),
            "database row or lock is held by another operation and was not released in time"
        );
    }
    assert_eq!(later_request.code(), Code::NotFound);
    assert!(exit_status.success());
}

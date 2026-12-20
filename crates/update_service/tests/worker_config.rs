//! Tests for `update_service` settings, worker options, OpenTelemetry runtime options, and runner.

mod support;

use std::collections::{BTreeMap, HashMap};
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context as _, ensure};
use common::{CommonSettings, ObservabilitySettings};
use echora_domain::{EntityType, Provider};
use echora_protos::postgres_service_proto::v1::EntityPage;
use echora_protos::shared_proto::v1::{EntityType as ProtoEntityType, PageKey as ProtoPageKey};
use object_store::ObjectStoreExt as _;
use support::{
    MockCatalogueState, complete_refresh_workflow, find_free_port,
    start_configurable_mock_grpc_server, start_mock_grpc_server,
};
use temporal_workflows::testing::start_local_environment;
use temporal_workflows::{
    BulkRefreshSettings, DEFAULT_ANIDB_DAILY_BUDGET, DEFAULT_TEMPORAL_NAMESPACE,
    EPISODE_TRACKING_TASK_QUEUE, PAGE_FETCH_PROVIDERS, REFRESH_TRIGGER_SEARCH_ATTRIBUTE,
    REQUESTED_MERGES_INTERVAL, REQUESTED_MERGES_SCHEDULE_ID, SWEEP_CATALOGUE_INTERVAL,
    SWEEP_CATALOGUE_SCHEDULE_ID, SweepCatalogueInput, SweepCatalogueWorkflow,
    TRACK_EPISODES_INTERVAL, TRACK_EPISODES_SCHEDULE_ID, TrackEpisodesWorkflow,
    UPDATE_SERVICE_TASK_QUEUE, UpdateServicePorts, WorkerQueueSpec, has_page_fetcher,
    resolve_provider_worker_policy,
};
use temporalio_client::RpcOptions;
use temporalio_client::schedules::{
    PauseScheduleOptions, ScheduleAction, ScheduleDescriptionAction, ScheduleOverlapPolicy,
    ScheduleSpec,
};
use temporalio_client::tonic::Request;
use temporalio_client::{Client, ClientOptions};
use temporalio_common::protos::temporal::api::enums::v1::{IndexedValueType, TaskQueueType};
use temporalio_common::protos::temporal::api::operatorservice::v1::{
    AddSearchAttributesRequest, ListSearchAttributesRequest,
};
use temporalio_common::protos::temporal::api::taskqueue::v1::TaskQueue;
use temporalio_common::protos::temporal::api::workflowservice::v1::DescribeTaskQueueRequest;
use temporalio_common::worker::VersioningBehavior;
use temporalio_sdk::testing::{LocalServer, LocalWorkflowEnvironmentOptions, WorkflowEnvironment};
use update_service::{
    QueueConfigSettings, UpdateServiceSettings, build_all_worker_options, build_runtime_options,
    configure_provider_queues, configure_provider_queues_with_client, create_or_update_schedules,
    list_worker_queue_specs, run_workers,
};
use uuid::Uuid;

const WORKFLOW_WAIT: Duration = Duration::from_secs(30);

fn build_vars(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
        .collect()
}

fn load_settings(pairs: &[(&str, &str)]) -> anyhow::Result<UpdateServiceSettings> {
    UpdateServiceSettings::from_vars(&build_vars(pairs))
}

fn otel_disabled_common_settings() -> CommonSettings {
    CommonSettings {
        observability: ObservabilitySettings {
            otel_enabled: false,
            ..ObservabilitySettings::default()
        },
        ..CommonSettings::default()
    }
}

fn load_settings_error(pairs: &[(&str, &str)]) -> String {
    match load_settings(pairs) {
        Ok(settings) => panic!("expected settings error for {pairs:?}, loaded {settings:?}"),
        Err(settings_error) => format!("{settings_error:#}"),
    }
}

async fn start_bare_environment(port: u16) -> anyhow::Result<WorkflowEnvironment<LocalServer>> {
    let options = LocalWorkflowEnvironmentOptions::builder()
        .client_options(ClientOptions::new(DEFAULT_TEMPORAL_NAMESPACE).build())
        .port(port)
        .build();
    Ok(WorkflowEnvironment::start_local(options).await?)
}

async fn wait_for_refresh_trigger(client: &Client) -> anyhow::Result<i32> {
    tokio::time::timeout(WORKFLOW_WAIT, async {
        loop {
            if let Some(attribute_type) = find_refresh_trigger_type(client).await? {
                return Ok(attribute_type);
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .context("RefreshTrigger was never created")?
}

async fn find_refresh_trigger_type(client: &Client) -> anyhow::Result<Option<i32>> {
    let listed_attributes = client
        .connection()
        .operator_service()
        .list_search_attributes(Request::new(ListSearchAttributesRequest {
            namespace: DEFAULT_TEMPORAL_NAMESPACE.to_owned(),
        }))
        .await?
        .into_inner();
    Ok(listed_attributes
        .custom_attributes
        .get(REFRESH_TRIGGER_SEARCH_ATTRIBUTE)
        .copied())
}

#[test]
fn settings_from_vars_no_vars_uses_defaults() -> anyhow::Result<()> {
    let settings = load_settings(&[])?;
    assert_eq!(
        settings.connection.target.as_str(),
        "http://localhost:7233/"
    );
    assert!(settings.connection.tls_options.is_none());
    assert!(settings.connection.api_key.is_none());
    assert_eq!(settings.namespace, "echora-dev");
    assert_eq!(
        settings.deployment_version.deployment_name,
        "update-service"
    );
    assert_eq!(
        settings.deployment_version.build_id,
        env!("CARGO_PKG_VERSION")
    );
    assert_eq!(settings.versioning_behavior, None);
    assert_eq!(
        settings.postgres_service_address.as_str(),
        "http://localhost:8004/"
    );
    assert_eq!(
        settings.enrichment_service_address.as_str(),
        "http://localhost:8002/"
    );
    assert_eq!(
        settings.enrichment_fetch_service_address.as_str(),
        "http://localhost:8002/"
    );
    assert_eq!(
        settings.enrichment_merge_service_address.as_str(),
        "http://localhost:8002/"
    );
    assert_eq!(settings.refresh_after_days, 7);
    assert_eq!(settings.merge_version, 1);
    assert_eq!(settings.merge_first_wait_minutes, 10);
    assert_eq!(settings.anidb_daily_budget, DEFAULT_ANIDB_DAILY_BUDGET);
    assert_eq!(settings.graceful_shutdown_period, Duration::from_secs(20));
    assert_eq!(
        settings
            .budgeted_providers
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![Provider::AniDb]
    );
    assert_eq!(
        settings.bulk_refresh_settings,
        BulkRefreshSettings::default()
    );
    assert_eq!(
        settings.seed_store_url.as_str(),
        "file:///app/data/seed_cleaning"
    );
    assert_eq!(
        settings.refresh_settings().budgeted_providers(),
        &settings.budgeted_providers
    );
    Ok(())
}

#[test]
fn settings_from_vars_overrides_replace_defaults() -> anyhow::Result<()> {
    let settings = load_settings(&[
        ("TEMPORAL_ADDRESS", "temporal:7233"),
        ("TEMPORAL_NAMESPACE", "echora"),
        ("POSTGRES_SERVICE_ADDRESS", "postgres-service:8004"),
        ("ENRICHMENT_SERVICE_ADDRESS", "https://enrichment:8002"),
        ("ENRICHMENT_FETCH_SERVICE_ADDRESS", "enrichment-fetch:8002"),
        (
            "ENRICHMENT_MERGE_SERVICE_ADDRESS",
            "https://enrichment-merge:8002",
        ),
        ("REFRESH_AFTER_DAYS", "14"),
        ("MERGE_VERSION", "3"),
        ("MERGE_FIRST_WAIT_MINUTES", "5"),
        ("ANIDB_DAILY_BUDGET", "120"),
        ("WORKER_GRACEFUL_SHUTDOWN_SECONDS", "25"),
        ("WORKER_DEPLOYMENT_NAME", "custom-worker"),
        ("WORKER_BUILD_ID", "build-42"),
        ("WORKER_VERSIONING_BEHAVIOR", "pinned"),
        ("BUDGETED_PROVIDERS", " anidb , mal ,"),
        ("SWEEP_PAGE_SIZE", "250"),
        ("ON_DEMAND_REFRESH_AGE_YEARS", "0"),
        ("MAX_PENDING_BULK_REFRESHES", "100"),
        ("SEED_STORE_URL", "s3://echora-seed/cleaning"),
    ])?;
    assert_eq!(
        settings.seed_store_url.as_str(),
        "s3://echora-seed/cleaning"
    );
    assert_eq!(
        settings
            .budgeted_providers
            .iter()
            .copied()
            .collect::<Vec<_>>(),
        vec![Provider::Mal, Provider::AniDb]
    );
    assert_eq!(settings.bulk_refresh_settings.page_size(), 250);
    assert_eq!(
        settings.bulk_refresh_settings.on_demand_refresh_age_years(),
        0
    );
    assert_eq!(
        settings.bulk_refresh_settings.max_pending_bulk_refreshes(),
        100
    );
    assert!(
        settings
            .refresh_settings()
            .budgeted_providers()
            .contains(&Provider::Mal)
    );
    assert_eq!(settings.connection.target.as_str(), "http://temporal:7233/");
    assert_eq!(settings.namespace, "echora");
    assert_eq!(
        settings.postgres_service_address.as_str(),
        "http://postgres-service:8004/"
    );
    assert_eq!(
        settings.enrichment_service_address.as_str(),
        "https://enrichment:8002/"
    );
    assert_eq!(
        settings.enrichment_fetch_service_address.as_str(),
        "http://enrichment-fetch:8002/"
    );
    assert_eq!(
        settings.enrichment_merge_service_address.as_str(),
        "https://enrichment-merge:8002/"
    );
    assert_eq!(settings.refresh_after_days, 14);
    assert_eq!(settings.merge_version, 3);
    assert_eq!(settings.merge_first_wait_minutes, 5);
    assert_eq!(settings.anidb_daily_budget.get(), 120);
    assert_eq!(settings.graceful_shutdown_period, Duration::from_secs(25));
    assert_eq!(settings.deployment_version.deployment_name, "custom-worker");
    assert_eq!(settings.deployment_version.build_id, "build-42");
    assert_eq!(
        settings.versioning_behavior,
        Some(VersioningBehavior::Pinned)
    );
    let debug_output = format!("{settings:?}");
    assert!(debug_output.contains("enrichment_fetch_service_address"));
    assert!(debug_output.contains("enrichment_merge_service_address"));
    assert!(debug_output.contains("anidb_daily_budget"));
    assert!(debug_output.contains("budgeted_providers"));
    assert!(debug_output.contains("bulk_refresh_settings"));
    assert!(debug_output.contains("seed_store_url"));
    Ok(())
}

#[test]
fn settings_from_vars_blank_budgeted_providers_budget_no_provider() -> anyhow::Result<()> {
    for blank_value in ["", " ", " , "] {
        let settings = load_settings(&[("BUDGETED_PROVIDERS", blank_value)])?;
        assert!(
            settings.budgeted_providers.is_empty(),
            "{blank_value:?} must budget no provider"
        );
        assert!(settings.refresh_settings().budgeted_providers().is_empty());
    }
    Ok(())
}

#[test]
fn settings_from_vars_invalid_budget_and_sweep_values_fail() {
    for (setting_name, raw_value, expected_message) in [
        (
            "BUDGETED_PROVIDERS",
            "anidb,bogus",
            "invalid BUDGETED_PROVIDERS: \"bogus\" is not a provider",
        ),
        (
            "SWEEP_PAGE_SIZE",
            "0",
            "invalid sweep settings: page_size must be between 1 and 1000, got 0",
        ),
        (
            "SWEEP_PAGE_SIZE",
            "1001",
            "invalid sweep settings: page_size must be between 1 and 1000, got 1001",
        ),
        ("SWEEP_PAGE_SIZE", "many", "invalid SWEEP_PAGE_SIZE"),
        (
            "ON_DEMAND_REFRESH_AGE_YEARS",
            "1001",
            "on_demand_refresh_age_years must be between 0 and 1000, got 1001",
        ),
        (
            "ON_DEMAND_REFRESH_AGE_YEARS",
            "-1",
            "invalid ON_DEMAND_REFRESH_AGE_YEARS",
        ),
        (
            "MAX_PENDING_BULK_REFRESHES",
            "0",
            "invalid sweep settings: max_pending_bulk_refreshes must be >= 1, got 0",
        ),
        (
            "SEED_STORE_URL",
            "data/seed_cleaning",
            "invalid SEED_STORE_URL: \"data/seed_cleaning\" is not a URL",
        ),
        (
            "SEED_STORE_URL",
            "ftp://seed-host/cleaning",
            "invalid SEED_STORE_URL: \"ftp://seed-host/cleaning\" names no store object_store knows",
        ),
    ] {
        let error_message = load_settings_error(&[(setting_name, raw_value)]);
        assert!(
            error_message.contains(expected_message),
            "{setting_name}={raw_value:?} produced {error_message:?}"
        );
    }
}

#[test]
fn settings_from_vars_api_key_enables_tls_and_https() -> anyhow::Result<()> {
    let settings = load_settings(&[
        ("TEMPORAL_ADDRESS", "echora.tmprl.cloud:7233"),
        ("TEMPORAL_API_KEY", "secret-key"),
    ])?;
    assert_eq!(
        settings.connection.target.as_str(),
        "https://echora.tmprl.cloud:7233/"
    );
    assert!(settings.connection.tls_options.is_some());
    assert_eq!(settings.connection.api_key.as_deref(), Some("secret-key"));
    Ok(())
}

#[test]
fn settings_from_vars_tls_flag_selects_scheme() -> anyhow::Result<()> {
    let tls_on = load_settings(&[
        ("TEMPORAL_ADDRESS", "temporal:7233"),
        ("TEMPORAL_TLS", "true"),
    ])?;
    assert_eq!(tls_on.connection.target.as_str(), "https://temporal:7233/");
    assert!(tls_on.connection.tls_options.is_some());

    let tls_off_with_key = load_settings(&[
        ("TEMPORAL_ADDRESS", "temporal:7233"),
        ("TEMPORAL_API_KEY", "secret-key"),
        ("TEMPORAL_TLS", "false"),
    ])?;
    assert_eq!(
        tls_off_with_key.connection.target.as_str(),
        "http://temporal:7233/"
    );
    assert!(tls_off_with_key.connection.tls_options.is_none());
    Ok(())
}

#[test]
fn settings_from_vars_explicit_scheme_kept() -> anyhow::Result<()> {
    let settings = load_settings(&[("TEMPORAL_ADDRESS", "https://temporal.internal:7233")])?;
    assert_eq!(
        settings.connection.target.as_str(),
        "https://temporal.internal:7233/"
    );
    Ok(())
}

#[test]
fn settings_from_vars_invalid_address_fails() {
    for address in ["", "http://", "http://[::1", "temporal:7233/path"] {
        let settings_error = load_settings_error(&[("TEMPORAL_ADDRESS", address)]);
        assert!(
            settings_error.contains("invalid Temporal connection settings"),
            "address {address:?} gave {settings_error}"
        );
    }
    for (var, bad_value) in [
        ("POSTGRES_SERVICE_ADDRESS", "postgres:8004/path"),
        ("POSTGRES_SERVICE_ADDRESS", "http://[::1"),
        ("ENRICHMENT_SERVICE_ADDRESS", "ftp://enrichment:8002"),
        ("ENRICHMENT_FETCH_SERVICE_ADDRESS", "fetch:8002/path"),
        ("ENRICHMENT_MERGE_SERVICE_ADDRESS", "ftp://merge:8002"),
        ("REFRESH_AFTER_DAYS", "0"),
        ("MERGE_VERSION", "-1"),
        ("MERGE_FIRST_WAIT_MINUTES", "abc"),
        ("ANIDB_DAILY_BUDGET", "0"),
        ("ANIDB_DAILY_BUDGET", "-5"),
        ("ANIDB_DAILY_BUDGET", "abc"),
        ("WORKER_GRACEFUL_SHUTDOWN_SECONDS", "-5"),
    ] {
        let settings_error = load_settings_error(&[(var, bad_value)]);
        assert!(
            settings_error.contains(var),
            "{var}={bad_value:?} gave {settings_error}"
        );
    }
}

#[test]
fn settings_from_vars_client_certificate_without_key_fails() {
    let settings_error = load_settings_error(&[
        ("TEMPORAL_TLS", "true"),
        ("TEMPORAL_TLS_CLIENT_CERT_DATA", "certificate"),
    ]);
    assert!(settings_error.contains("client key"), "{settings_error}");
}

#[test]
fn settings_from_vars_blank_values_use_defaults() -> anyhow::Result<()> {
    let settings = load_settings(&[
        ("TEMPORAL_NAMESPACE", "  "),
        ("WORKER_DEPLOYMENT_NAME", " "),
        ("WORKER_BUILD_ID", ""),
        ("WORKER_VERSIONING_BEHAVIOR", ""),
        ("ENRICHMENT_SERVICE_ADDRESS", "http://shared:8002"),
        ("ENRICHMENT_FETCH_SERVICE_ADDRESS", "  "),
        ("ENRICHMENT_MERGE_SERVICE_ADDRESS", ""),
        ("ANIDB_DAILY_BUDGET", " "),
    ])?;
    assert_eq!(settings.namespace, "echora-dev");
    assert_eq!(
        settings.deployment_version.deployment_name,
        "update-service"
    );
    assert_eq!(
        settings.deployment_version.build_id,
        env!("CARGO_PKG_VERSION")
    );
    assert_eq!(settings.versioning_behavior, None);
    assert_eq!(
        settings.enrichment_fetch_service_address.as_str(),
        "http://shared:8002/"
    );
    assert_eq!(
        settings.enrichment_merge_service_address.as_str(),
        "http://shared:8002/"
    );
    assert_eq!(settings.anidb_daily_budget, DEFAULT_ANIDB_DAILY_BUDGET);
    Ok(())
}

#[test]
fn settings_from_vars_versioning_requires_both_build_id_and_behavior() -> anyhow::Result<()> {
    let unversioned = load_settings(&[])?;
    assert_eq!(unversioned.versioning_behavior, None);
    assert_eq!(
        unversioned.deployment_version.build_id,
        env!("CARGO_PKG_VERSION")
    );

    for (behavior_value, expected_behavior) in [
        ("pinned", VersioningBehavior::Pinned),
        ("PINNED", VersioningBehavior::Pinned),
        ("auto_upgrade", VersioningBehavior::AutoUpgrade),
        ("auto-upgrade", VersioningBehavior::AutoUpgrade),
        ("Auto_Upgrade", VersioningBehavior::AutoUpgrade),
    ] {
        let settings = load_settings(&[
            ("WORKER_VERSIONING_BEHAVIOR", behavior_value),
            ("WORKER_BUILD_ID", "build-1"),
        ])?;
        assert_eq!(settings.versioning_behavior, Some(expected_behavior));
        assert_eq!(settings.deployment_version.build_id, "build-1");
    }

    for behavior_value in ["sometimes", "unspecified", "auto"] {
        let settings_error = load_settings_error(&[
            ("WORKER_VERSIONING_BEHAVIOR", behavior_value),
            ("WORKER_BUILD_ID", "build-1"),
        ]);
        assert!(
            settings_error.contains("invalid WORKER_VERSIONING_BEHAVIOR"),
            "{settings_error}"
        );
    }

    for build_id_value in [None, Some(""), Some("  ")] {
        let mut pairs = vec![("WORKER_VERSIONING_BEHAVIOR", "pinned")];
        pairs.extend(build_id_value.map(|build_id| ("WORKER_BUILD_ID", build_id)));
        let settings_error = load_settings_error(&pairs);
        assert!(
            settings_error.contains("WORKER_BUILD_ID must be set"),
            "{settings_error}"
        );
    }

    for behavior_value in [None, Some(""), Some("  ")] {
        let mut pairs = vec![("WORKER_BUILD_ID", "build-1")];
        pairs.extend(behavior_value.map(|behavior| ("WORKER_VERSIONING_BEHAVIOR", behavior)));
        let settings_error = load_settings_error(&pairs);
        assert!(
            settings_error.contains("WORKER_VERSIONING_BEHAVIOR must be set"),
            "{settings_error}"
        );
    }
    Ok(())
}

#[test]
fn settings_from_vars_episode_tracking_defaults_overrides_and_validation() -> anyhow::Result<()> {
    // The documented defaults come first, then each bad value names its setting.
    let defaults = load_settings(&[])?;
    assert_eq!(defaults.episode_tracking_settings.get_window_days(), 7);
    assert_eq!(defaults.episode_tracking_settings.get_retry_days(), 3);
    assert_eq!(
        defaults.episode_tracking_settings.get_follow_up_days(),
        &[1, 3, 7]
    );
    assert_eq!(defaults.episode_tracking_settings.get_daily_retries(), 3);
    assert_eq!(defaults.episode_tracking_settings.get_retry_wait_hours(), 2);

    let custom = load_settings(&[
        ("EPISODE_TRACKING_WINDOW_DAYS", "14"),
        ("EPISODE_RETRY_DAYS", "0"),
        ("EPISODE_FOLLOW_UP_DAYS", "2, 5, 10"),
        ("EPISODE_DAILY_RETRIES", "0"),
        ("EPISODE_RETRY_WAIT_HOURS", "4"),
    ])?;
    assert_eq!(custom.episode_tracking_settings.get_window_days(), 14);
    assert_eq!(custom.episode_tracking_settings.get_retry_days(), 0);
    assert_eq!(
        custom.episode_tracking_settings.get_follow_up_days(),
        &[2, 5, 10]
    );
    assert_eq!(custom.episode_tracking_settings.get_daily_retries(), 0);
    assert_eq!(custom.episode_tracking_settings.get_retry_wait_hours(), 4);

    let empty_follow_ups = load_settings(&[("EPISODE_FOLLOW_UP_DAYS", "  ")])?;
    assert_eq!(
        empty_follow_ups
            .episode_tracking_settings
            .get_follow_up_days(),
        &[] as &[u32]
    );

    for (var_name, invalid_value) in [
        ("EPISODE_TRACKING_WINDOW_DAYS", "0"),
        ("EPISODE_TRACKING_WINDOW_DAYS", "36501"),
        ("EPISODE_TRACKING_WINDOW_DAYS", "abc"),
        ("EPISODE_RETRY_DAYS", "-1"),
        ("EPISODE_RETRY_DAYS", "36501"),
        ("EPISODE_FOLLOW_UP_DAYS", "0,1"),
        ("EPISODE_FOLLOW_UP_DAYS", "3,1"),
        ("EPISODE_FOLLOW_UP_DAYS", "1,1"),
        ("EPISODE_FOLLOW_UP_DAYS", "1,,3"),
        ("EPISODE_FOLLOW_UP_DAYS", "1.5"),
        ("EPISODE_DAILY_RETRIES", "-1"),
        ("EPISODE_RETRY_WAIT_HOURS", "0"),
    ] {
        let error = load_settings_error(&[(var_name, invalid_value)]);
        assert!(
            error.contains(var_name),
            "expected {var_name} in error for {invalid_value:?}: {error}"
        );
    }
    Ok(())
}

#[test]
fn compose_files_pass_every_episode_tracking_setting_to_update_service() -> anyhow::Result<()> {
    for compose_name in ["docker-compose.dev.yml", "docker-compose.prd.yml"] {
        let compose_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../docker")
            .join(compose_name);
        let compose_yaml = std::fs::read_to_string(&compose_path)
            .with_context(|| format!("read {}", compose_path.display()))?;
        for setting in [
            "EPISODE_TRACKING_WINDOW_DAYS",
            "EPISODE_RETRY_DAYS",
            "EPISODE_FOLLOW_UP_DAYS",
            "EPISODE_DAILY_RETRIES",
            "EPISODE_RETRY_WAIT_HOURS",
        ] {
            assert!(
                compose_yaml.contains(&format!("- {setting}=${{{setting}")),
                "{compose_name} does not pass {setting} on"
            );
        }
    }
    Ok(())
}

#[test]
fn settings_debug_api_key_redacted() -> anyhow::Result<()> {
    let settings = load_settings(&[
        ("TEMPORAL_ADDRESS", "echora.tmprl.cloud:7233"),
        ("TEMPORAL_API_KEY", "552d3454-secret-api-key"),
    ])?;
    let rendered_settings = format!("{settings:?}");
    assert!(rendered_settings.contains("UpdateServiceSettings"));
    assert!(rendered_settings.contains("<redacted>"));
    assert!(rendered_settings.contains("echora.tmprl.cloud"));
    assert!(!rendered_settings.contains("552d3454-secret-api-key"));
    Ok(())
}

#[test]
fn list_worker_queue_specs_update_service_then_every_page_fetch_provider() {
    let expected_specs: Vec<WorkerQueueSpec> = [
        WorkerQueueSpec::UpdateService,
        WorkerQueueSpec::EpisodeTracking,
    ]
    .into_iter()
    .chain(
        PAGE_FETCH_PROVIDERS
            .into_iter()
            .map(WorkerQueueSpec::Provider),
    )
    .collect();
    assert_eq!(list_worker_queue_specs(), expected_specs);
    assert!(!list_worker_queue_specs().contains(&WorkerQueueSpec::AgentService));
    for provider in Provider::ALL {
        assert_eq!(
            list_worker_queue_specs().contains(&WorkerQueueSpec::Provider(provider)),
            has_page_fetcher(provider, EntityType::Anime)
        );
    }
}

#[test]
fn build_all_worker_options_one_option_per_queue_with_shared_deployment() -> anyhow::Result<()> {
    let ports = UpdateServicePorts::noop();
    for versioning_pairs in [
        vec![],
        vec![
            ("WORKER_VERSIONING_BEHAVIOR", "pinned"),
            ("WORKER_BUILD_ID", "build-7"),
        ],
        vec![
            ("WORKER_VERSIONING_BEHAVIOR", "auto_upgrade"),
            ("WORKER_BUILD_ID", "build-8"),
        ],
    ] {
        let settings = load_settings(&versioning_pairs)?;
        let all_options = build_all_worker_options(&settings, &ports)?;
        let task_queues: Vec<&str> = all_options
            .iter()
            .map(|options| options.task_queue.as_str())
            .collect();
        let expected_task_queues: Vec<&str> = list_worker_queue_specs()
            .into_iter()
            .map(WorkerQueueSpec::task_queue)
            .collect();
        assert_eq!(task_queues, expected_task_queues);
        // With versioning on, only episode-tracking always upgrades. With it off,
        // every worker is unversioned.
        for options in &all_options {
            let expected_behavior = if options.task_queue == "episode-tracking" {
                settings
                    .versioning_behavior
                    .map(|_| VersioningBehavior::AutoUpgrade)
            } else {
                settings.versioning_behavior
            };
            assert_eq!(
                options.deployment_options.version,
                settings.deployment_version
            );
            assert_eq!(
                options.deployment_options.use_worker_versioning,
                settings.versioning_behavior.is_some()
            );
            assert_eq!(
                options.deployment_options.default_versioning_behavior,
                expected_behavior
            );
            assert_eq!(
                options.graceful_shutdown_period,
                Some(settings.graceful_shutdown_period)
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn build_runtime_options_supports_disabled_and_otlp_metrics() -> anyhow::Result<()> {
    let disabled = otel_disabled_common_settings();
    let _default_opts = build_runtime_options(&disabled)?;
    let enabled = CommonSettings {
        environment: "production".to_owned(),
        observability: ObservabilitySettings {
            otel_enabled: true,
            otel_enable_metrics: true,
            otel_exporter_otlp_endpoint: "http://127.0.0.1:4317".to_owned(),
            ..ObservabilitySettings::default()
        },
        ..CommonSettings::default()
    };
    let _otel_opts = build_runtime_options(&enabled)?;
    let bad_endpoint = CommonSettings {
        observability: ObservabilitySettings {
            otel_enabled: true,
            otel_enable_metrics: true,
            otel_exporter_otlp_endpoint: "http://[::1".to_owned(),
            ..ObservabilitySettings::default()
        },
        ..CommonSettings::default()
    };
    assert!(build_runtime_options(&bad_endpoint).is_err());
    Ok(())
}

#[tokio::test]
async fn run_workers_running_workers_complete_workflow_then_stop_cleanly() -> anyhow::Result<()> {
    let port = find_free_port()?;
    let environment = start_local_environment(Some(port)).await?;
    let grpc_endpoint = start_mock_grpc_server().await?;
    let address = format!("127.0.0.1:{port}");
    let settings = load_settings(&[
        ("TEMPORAL_ADDRESS", address.as_str()),
        ("POSTGRES_SERVICE_ADDRESS", grpc_endpoint.as_str()),
        ("ENRICHMENT_SERVICE_ADDRESS", grpc_endpoint.as_str()),
    ])?;
    let client = environment.client().clone();

    let (shutdown_sender, shutdown_receiver) = tokio::sync::oneshot::channel::<()>();
    let workflow_check = async {
        let check_outcome = complete_refresh_workflow(&client, Uuid::now_v7(), WORKFLOW_WAIT).await;
        let _ = shutdown_sender.send(());
        check_outcome
    };
    let common_settings = otel_disabled_common_settings();
    let (run_outcome, check_outcome) = tokio::join!(
        run_workers(&settings, &common_settings, async {
            drop(shutdown_receiver.await);
        }),
        workflow_check,
    );
    check_outcome?;
    run_outcome?;
    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
#[expect(
    clippy::too_many_lines,
    reason = "one Temporal server checks creation, update, no rewrite and a refused create"
)]
async fn create_or_update_schedules_creates_then_updates_interval_keeping_pause()
-> anyhow::Result<()> {
    let environment = start_local_environment(None).await?;
    let client = environment.client().clone();
    create_or_update_schedules(&client).await?;

    for (schedule_id, workflow_type, task_queue, interval) in [
        (
            SWEEP_CATALOGUE_SCHEDULE_ID,
            "SweepCatalogueWorkflow",
            UPDATE_SERVICE_TASK_QUEUE,
            SWEEP_CATALOGUE_INTERVAL,
        ),
        (
            REQUESTED_MERGES_SCHEDULE_ID,
            "RequestedMergesWorkflow",
            UPDATE_SERVICE_TASK_QUEUE,
            REQUESTED_MERGES_INTERVAL,
        ),
        (
            TRACK_EPISODES_SCHEDULE_ID,
            "TrackEpisodesWorkflow",
            EPISODE_TRACKING_TASK_QUEUE,
            TRACK_EPISODES_INTERVAL,
        ),
    ] {
        let description = client
            .get_schedule_handle(schedule_id)
            .describe(RpcOptions::default())
            .await?;
        let ScheduleDescriptionAction::StartWorkflow(start_action) = description.action() else {
            anyhow::bail!("{schedule_id} must start a workflow");
        };
        ensure!(start_action.workflow_type() == workflow_type);
        ensure!(start_action.task_queue() == task_queue);
        ensure!(start_action.workflow_id() == schedule_id);
        let schedule = description
            .raw()
            .schedule
            .as_ref()
            .context("described schedule has a definition")?;
        let interval_seconds = schedule
            .spec
            .as_ref()
            .and_then(|spec| spec.interval.first())
            .and_then(|interval_spec| interval_spec.interval)
            .map(|interval_duration| interval_duration.seconds);
        ensure!(interval_seconds == Some(i64::try_from(interval.as_secs())?));
        ensure!(
            schedule
                .policies
                .as_ref()
                .is_some_and(|policies| policies.overlap_policy == 1),
            "{schedule_id} must set the Skip overlap policy"
        );
        ensure!(!description.paused());
    }
    ensure!(SWEEP_CATALOGUE_INTERVAL == Duration::from_hours(24));
    ensure!(REQUESTED_MERGES_INTERVAL == Duration::from_mins(15));
    ensure!(TRACK_EPISODES_INTERVAL == Duration::from_hours(24));

    // An outdated action is replaced while the operator's pause and note stay.
    let track_schedule = client.get_schedule_handle(TRACK_EPISODES_SCHEDULE_ID);
    track_schedule
        .pause(Some("maintenance"), PauseScheduleOptions::default())
        .await?;
    track_schedule
        .update(
            |update| {
                update.set_action(ScheduleAction::start_workflow(
                    TrackEpisodesWorkflow::run,
                    (),
                    UPDATE_SERVICE_TASK_QUEUE,
                    TRACK_EPISODES_SCHEDULE_ID,
                ));
            },
            RpcOptions::default(),
        )
        .await?;
    create_or_update_schedules(&client).await?;
    let updated_track = track_schedule.describe(RpcOptions::default()).await?;
    ensure!(updated_track.paused());
    ensure!(updated_track.note() == Some("maintenance"));
    let ScheduleDescriptionAction::StartWorkflow(track_action) = updated_track.action() else {
        anyhow::bail!("the track-episodes schedule must start a workflow");
    };
    ensure!(track_action.task_queue() == EPISODE_TRACKING_TASK_QUEUE);

    let sweep_schedule = client.get_schedule_handle(SWEEP_CATALOGUE_SCHEDULE_ID);
    sweep_schedule
        .pause(Some("operator pause"), PauseScheduleOptions::default())
        .await?;
    sweep_schedule
        .update(
            |update| {
                update
                    .set_spec(ScheduleSpec::from_interval(Duration::from_hours(168)))
                    .set_overlap_policy(ScheduleOverlapPolicy::AllowAll)
                    .set_action(ScheduleAction::start_workflow(
                        SweepCatalogueWorkflow::run,
                        SweepCatalogueInput {
                            refreshes_started: 7,
                            ..SweepCatalogueInput::default()
                        },
                        UPDATE_SERVICE_TASK_QUEUE,
                        SWEEP_CATALOGUE_SCHEDULE_ID,
                    ));
            },
            RpcOptions::default(),
        )
        .await?;
    create_or_update_schedules(&client).await?;
    let updated_sweep = sweep_schedule.describe(RpcOptions::default()).await?;
    ensure!(
        updated_sweep.paused(),
        "an update must keep the operator's pause"
    );
    ensure!(updated_sweep.note() == Some("operator pause"));
    let ScheduleDescriptionAction::StartWorkflow(updated_action) = updated_sweep.action() else {
        anyhow::bail!("the sweep schedule must start a workflow");
    };
    ensure!(
        updated_action.args::<SweepCatalogueInput>().await? == Some(SweepCatalogueInput::default()),
        "an update must replace an outdated workflow input"
    );
    let updated_schedule = updated_sweep
        .raw()
        .schedule
        .as_ref()
        .context("described schedule has a definition")?;
    ensure!(
        updated_schedule
            .spec
            .as_ref()
            .and_then(|spec| spec.interval.first())
            .and_then(|interval_spec| interval_spec.interval)
            .map(|interval_duration| interval_duration.seconds)
            == Some(86_400)
    );
    ensure!(
        updated_schedule
            .policies
            .as_ref()
            .is_some_and(|policies| policies.overlap_policy == 1)
    );

    let merge_pass_schedule = client.get_schedule_handle(REQUESTED_MERGES_SCHEDULE_ID);
    let sweep_update_time = updated_sweep.update_time();
    let merge_pass_update_time = merge_pass_schedule
        .describe(RpcOptions::default())
        .await?
        .update_time();
    let track_update_time = updated_track.update_time();
    create_or_update_schedules(&client).await?;
    // An unchanged schedule is not rewritten.
    ensure!(
        track_schedule
            .describe(RpcOptions::default())
            .await?
            .update_time()
            == track_update_time,
        "an unchanged track-episodes schedule must not be rewritten"
    );
    ensure!(
        sweep_schedule
            .describe(RpcOptions::default())
            .await?
            .update_time()
            == sweep_update_time,
        "an unchanged sweep schedule must not be rewritten"
    );
    ensure!(
        merge_pass_schedule
            .describe(RpcOptions::default())
            .await?
            .update_time()
            == merge_pass_update_time,
        "an unchanged merge pass schedule must not be rewritten"
    );

    let missing_namespace_client = Client::new(
        client.connection().clone(),
        ClientOptions::new("missing-namespace").build(),
    )?;
    let create_error = create_or_update_schedules(&missing_namespace_client)
        .await
        .expect_err("a missing namespace must refuse the schedule");
    let create_message = format!("{create_error:#}");
    ensure!(
        create_message.contains("failed to create schedule sweep-catalogue"),
        "{create_message}"
    );

    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn run_workers_unreachable_server_fails_with_address() -> anyhow::Result<()> {
    let settings = load_settings(&[("TEMPORAL_ADDRESS", "127.0.0.1:1")])?;
    let common_settings = otel_disabled_common_settings();
    let Err(run_error) = run_workers(&settings, &common_settings, std::future::pending()).await
    else {
        anyhow::bail!("run_workers must fail without a server");
    };
    let run_message = format!("{run_error:#}");
    assert!(
        run_message.contains("failed to connect to Temporal at http://127.0.0.1:1/"),
        "{run_message}"
    );
    Ok(())
}

#[tokio::test]
async fn run_workers_unknown_namespace_fails_before_polling() -> anyhow::Result<()> {
    let port = find_free_port()?;
    let environment = start_local_environment(Some(port)).await?;
    let address = format!("127.0.0.1:{port}");
    let settings = load_settings(&[
        ("TEMPORAL_ADDRESS", address.as_str()),
        ("TEMPORAL_NAMESPACE", "missing-namespace"),
    ])?;
    let common_settings = otel_disabled_common_settings();
    let run_outcome = tokio::time::timeout(
        WORKFLOW_WAIT,
        run_workers(&settings, &common_settings, std::future::pending()),
    )
    .await
    .context("run_workers kept running against a missing namespace")?;
    let Err(run_error) = run_outcome else {
        anyhow::bail!("run_workers must fail for a missing namespace");
    };
    let run_message = format!("{run_error:#}");
    assert!(
        run_message.contains("Temporal namespace missing-namespace is not available"),
        "{run_message}"
    );
    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn run_workers_missing_search_attribute_creates_keyword_once() -> anyhow::Result<()> {
    let port = find_free_port()?;
    let environment = start_bare_environment(port).await?;
    let address = format!("127.0.0.1:{port}");
    let settings = load_settings(&[("TEMPORAL_ADDRESS", address.as_str())])?;
    let common_settings = otel_disabled_common_settings();
    let client = environment.client().clone();
    ensure!(find_refresh_trigger_type(&client).await?.is_none());

    for _ in 0..2 {
        let (run_outcome, wait_outcome) = tokio::join!(
            run_workers(&settings, &common_settings, async {
                let _ = wait_for_refresh_trigger(&client).await;
            }),
            wait_for_refresh_trigger(&client),
        );
        run_outcome?;
        ensure!(wait_outcome? == i32::from(IndexedValueType::Keyword));
    }
    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn run_workers_refresh_trigger_wrong_type_fails() -> anyhow::Result<()> {
    let port = find_free_port()?;
    let environment = start_bare_environment(port).await?;
    environment
        .client()
        .connection()
        .operator_service()
        .add_search_attributes(Request::new(AddSearchAttributesRequest {
            search_attributes: HashMap::from([(
                REFRESH_TRIGGER_SEARCH_ATTRIBUTE.to_owned(),
                i32::from(IndexedValueType::Text),
            )]),
            namespace: DEFAULT_TEMPORAL_NAMESPACE.to_owned(),
        }))
        .await?;
    let address = format!("127.0.0.1:{port}");
    let settings = load_settings(&[("TEMPORAL_ADDRESS", address.as_str())])?;
    let common_settings = otel_disabled_common_settings();

    let Err(run_error) = run_workers(&settings, &common_settings, std::future::pending()).await
    else {
        anyhow::bail!("run_workers must fail when RefreshTrigger is not a keyword");
    };
    let run_message = format!("{run_error:#}");
    assert!(run_message.contains("expected Keyword"), "{run_message}");
    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn run_workers_shutdown_during_startup_returns_promptly() -> anyhow::Result<()> {
    let silent_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let address = format!("127.0.0.1:{}", silent_listener.local_addr()?.port());
    let held_connections = tokio::spawn(async move {
        let mut open_sockets = Vec::new();
        while let Ok((socket, _)) = silent_listener.accept().await {
            open_sockets.push(socket);
        }
    });
    let settings = load_settings(&[("TEMPORAL_ADDRESS", address.as_str())])?;
    let common_settings = otel_disabled_common_settings();

    let run_outcome = tokio::time::timeout(
        Duration::from_secs(5),
        run_workers(&settings, &common_settings, std::future::ready(())),
    )
    .await
    .context("startup ignored shutdown while Temporal did not answer")?;
    run_outcome?;
    held_connections.abort();
    Ok(())
}

#[tokio::test]
async fn configure_provider_queues_applies_rate_limits_and_updates_idempotently()
-> anyhow::Result<()> {
    let environment = start_local_environment(None).await?;
    let client = environment.client().clone();

    let custom_budget = NonZeroU32::new(200).context("non-zero budget")?;
    let first_configured_queues =
        configure_provider_queues_with_client(&client, DEFAULT_TEMPORAL_NAMESPACE, custom_budget)
            .await?;
    assert_eq!(first_configured_queues.len(), PAGE_FETCH_PROVIDERS.len());
    let first_anidb_queue = first_configured_queues
        .iter()
        .find(|configured_queue| configured_queue.provider == Provider::AniDb)
        .context("first pass includes AniDB")?;
    assert_eq!(
        first_anidb_queue.to_string(),
        format!(
            "{}: {} rps",
            first_anidb_queue.task_queue, first_anidb_queue.queue_rps_limit
        )
    );

    let second_configured_queues = configure_provider_queues_with_client(
        &client,
        DEFAULT_TEMPORAL_NAMESPACE.to_owned(),
        DEFAULT_ANIDB_DAILY_BUDGET,
    )
    .await?;
    assert_eq!(second_configured_queues.len(), PAGE_FETCH_PROVIDERS.len());

    let mut workflow_service = client.connection().workflow_service();
    for configured_queue in &second_configured_queues {
        let expected_policy =
            resolve_provider_worker_policy(configured_queue.provider, DEFAULT_ANIDB_DAILY_BUDGET);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "comparing against Temporal RateLimit f32 proto"
        )]
        let expected_rps = expected_policy.queue_rps_limit as f32;
        assert!((configured_queue.queue_rps_limit - expected_rps).abs() < 1e-6);
        assert_eq!(
            configured_queue.to_string(),
            format!(
                "{}: {} rps",
                configured_queue.task_queue, configured_queue.queue_rps_limit
            )
        );

        let described_queue = workflow_service
            .describe_task_queue(Request::new(DescribeTaskQueueRequest {
                namespace: DEFAULT_TEMPORAL_NAMESPACE.to_owned(),
                task_queue: Some(TaskQueue {
                    name: configured_queue.task_queue.to_owned(),
                    ..TaskQueue::default()
                }),
                task_queue_type: i32::from(TaskQueueType::Activity),
                report_config: true,
                ..DescribeTaskQueueRequest::default()
            }))
            .await?
            .into_inner();
        let queue_config = described_queue
            .config
            .context("DescribeTaskQueue must report config")?;
        assert!(
            queue_config.fairness_weight_overrides.is_empty(),
            "configure-queues must leave server-side fairness overrides unset on {}",
            configured_queue.task_queue
        );
        let rate_limit_config = queue_config
            .queue_rate_limit
            .context("DescribeTaskQueue must report stored queue_rate_limit")?;
        let stored_rps = rate_limit_config
            .rate_limit
            .map(|rate_limit| rate_limit.requests_per_second)
            .context("queue_rate_limit must include rate_limit")?;
        assert!((stored_rps - expected_rps).abs() < 1e-6);

        let stored_reason = rate_limit_config
            .metadata
            .map(|metadata| metadata.reason)
            .unwrap_or_default();
        assert_eq!(stored_reason, expected_policy.rate_limit_reason);
    }

    environment.shutdown().await?;
    Ok(())
}

#[test]
fn queue_config_settings_ignores_worker_only_vars_and_redacts_api_key() -> anyhow::Result<()> {
    let queue_settings = QueueConfigSettings::from_vars(&build_vars(&[
        ("TEMPORAL_ADDRESS", "temporal.internal:7233"),
        ("TEMPORAL_NAMESPACE", "echora"),
        ("TEMPORAL_API_KEY", "super-secret-token"),
        ("ANIDB_DAILY_BUDGET", "180"),
        // Invalid/incomplete worker-only env vars must be ignored by configure-queues.
        ("WORKER_VERSIONING_BEHAVIOR", "pinned"),
        ("POSTGRES_SERVICE_ADDRESS", "not-a-valid-url://[::1"),
        ("ENRICHMENT_SERVICE_ADDRESS", "ftp://invalid/path"),
    ]))?;
    assert_eq!(
        queue_settings.connection.target.as_str(),
        "https://temporal.internal:7233/"
    );
    assert_eq!(queue_settings.namespace, "echora");
    assert_eq!(queue_settings.anidb_daily_budget.get(), 180);
    let debug_output = format!("{queue_settings:?}");
    assert!(!debug_output.contains("super-secret-token"));
    assert!(debug_output.contains("<redacted>"));
    assert!(debug_output.contains("anidb_daily_budget"));

    for invalid_budget in ["0", "-5", "abc"] {
        let budget_error =
            QueueConfigSettings::from_vars(&build_vars(&[("ANIDB_DAILY_BUDGET", invalid_budget)]))
                .expect_err("invalid budget must fail");
        assert!(
            format!("{budget_error:#}").contains("ANIDB_DAILY_BUDGET"),
            "{budget_error:#}"
        );
    }
    let address_error =
        QueueConfigSettings::from_vars(&build_vars(&[("TEMPORAL_ADDRESS", "temporal:7233/path")]))
            .expect_err("path in address must fail");
    assert!(
        format!("{address_error:#}").contains("invalid Temporal connection settings"),
        "{address_error:#}"
    );
    Ok(())
}

#[tokio::test]
async fn configure_provider_queues_end_to_end_and_error_paths() -> anyhow::Result<()> {
    let port = find_free_port()?;
    let environment = start_local_environment(Some(port)).await?;
    let address = format!("127.0.0.1:{port}");

    let valid_settings = load_settings(&[
        ("TEMPORAL_ADDRESS", address.as_str()),
        ("TEMPORAL_NAMESPACE", DEFAULT_TEMPORAL_NAMESPACE),
        ("ANIDB_DAILY_BUDGET", "180"),
    ])?;
    let configured_queues =
        configure_provider_queues(&valid_settings.to_queue_config_settings()).await?;
    assert_eq!(configured_queues.len(), PAGE_FETCH_PROVIDERS.len());

    let missing_namespace_settings = QueueConfigSettings::from_vars(&build_vars(&[
        ("TEMPORAL_ADDRESS", address.as_str()),
        ("TEMPORAL_NAMESPACE", "missing-namespace"),
    ]))?;
    let missing_namespace_error = configure_provider_queues(&missing_namespace_settings)
        .await
        .expect_err("missing namespace must fail");
    assert!(
        format!("{missing_namespace_error:#}")
            .contains("Temporal namespace missing-namespace is not available"),
        "{missing_namespace_error:#}"
    );

    let unreachable_settings =
        QueueConfigSettings::from_vars(&build_vars(&[("TEMPORAL_ADDRESS", "127.0.0.1:1")]))?;
    let unreachable_error = configure_provider_queues(&unreachable_settings)
        .await
        .expect_err("unreachable Temporal must fail");
    assert!(
        format!("{unreachable_error:#}").contains("failed to connect to Temporal"),
        "{unreachable_error:#}"
    );

    let rpc_error = configure_provider_queues_with_client(
        environment.client(),
        "missing-namespace",
        DEFAULT_ANIDB_DAILY_BUDGET,
    )
    .await
    .expect_err("UpdateTaskQueueConfig on missing namespace must fail");
    assert!(
        format!("{rpc_error:#}").contains("failed to configure Temporal activity rate limit"),
        "{rpc_error:#}"
    );

    environment.shutdown().await?;
    Ok(())
}

#[tokio::test]
async fn run_workers_split_enrichment_addresses_route_fetch_and_merge_separately()
-> anyhow::Result<()> {
    let port = find_free_port()?;
    let environment = start_local_environment(Some(port)).await?;
    let postgres_state = Arc::new(Mutex::new(MockCatalogueState {
        pages: vec![EntityPage {
            page_key: Some(ProtoPageKey {
                provider: Provider::AniList.as_str().to_owned(),
                entity_type: ProtoEntityType::Anime as i32,
                address: "1".to_owned(),
            }),
            ..EntityPage::default()
        }],
        ..MockCatalogueState::default()
    }));
    let fetch_state = Arc::new(Mutex::new(MockCatalogueState::default()));
    let merge_state = Arc::new(Mutex::new(MockCatalogueState::default()));
    let postgres_url = start_configurable_mock_grpc_server(postgres_state).await?;
    let fetch_url = start_configurable_mock_grpc_server(fetch_state.clone()).await?;
    let merge_url = start_configurable_mock_grpc_server(merge_state.clone()).await?;

    let address = format!("127.0.0.1:{port}");
    let settings = load_settings(&[
        ("TEMPORAL_ADDRESS", address.as_str()),
        ("POSTGRES_SERVICE_ADDRESS", postgres_url.as_str()),
        ("ENRICHMENT_FETCH_SERVICE_ADDRESS", fetch_url.as_str()),
        ("ENRICHMENT_MERGE_SERVICE_ADDRESS", merge_url.as_str()),
        ("MERGE_FIRST_WAIT_MINUTES", "0"),
    ])?;
    let client = environment.client().clone();

    let (shutdown_sender, shutdown_receiver) = tokio::sync::oneshot::channel::<()>();
    let workflow_check = async {
        let check_outcome = complete_refresh_workflow(&client, Uuid::now_v7(), WORKFLOW_WAIT).await;
        let _ = shutdown_sender.send(());
        check_outcome
    };
    let common_settings = otel_disabled_common_settings();
    let (run_outcome, check_outcome) = tokio::join!(
        run_workers(&settings, &common_settings, async {
            drop(shutdown_receiver.await);
        }),
        workflow_check,
    );
    check_outcome?;
    run_outcome?;
    environment.shutdown().await?;

    let fetch_guard = fetch_state.lock().expect("lock fetch state");
    assert!(fetch_guard.fetch_page_calls >= 1);
    assert_eq!(fetch_guard.merge_calls, 0);
    drop(fetch_guard);

    let merge_guard = merge_state.lock().expect("lock merge state");
    assert_eq!(merge_guard.fetch_page_calls, 0);
    assert!(merge_guard.merge_calls >= 1);
    drop(merge_guard);

    Ok(())
}

struct ParsedDynamicConfig {
    fairness_enabled: bool,
    read_partitions: BTreeMap<String, u32>,
    write_partitions: BTreeMap<String, u32>,
}

fn unquote_yaml_scalar(raw_scalar: &str) -> &str {
    let trimmed_scalar = raw_scalar.trim();
    trimmed_scalar
        .strip_prefix('"')
        .and_then(|scalar_body| scalar_body.strip_suffix('"'))
        .or_else(|| {
            trimmed_scalar
                .strip_prefix('\'')
                .and_then(|scalar_body| scalar_body.strip_suffix('\''))
        })
        .unwrap_or(trimmed_scalar)
}

fn parse_task_queue_from_inline_map(inline_constraints: &str) -> anyhow::Result<String> {
    ensure!(
        !inline_constraints.contains("namespace"),
        "provider partition rules must apply to all namespaces: {inline_constraints}"
    );
    let map_body = inline_constraints
        .trim()
        .strip_prefix('{')
        .and_then(|stripped| stripped.strip_suffix('}'))
        .with_context(|| format!("expected inline YAML map in {inline_constraints:?}"))?;
    for constraint_entry in map_body.split(',') {
        let (constraint_key, constraint_value) = constraint_entry
            .split_once(':')
            .with_context(|| format!("expected key: value pair in {constraint_entry:?}"))?;
        if constraint_key.trim() == "taskQueueName" {
            let queue_name = unquote_yaml_scalar(constraint_value);
            ensure!(
                !queue_name.is_empty(),
                "empty taskQueueName in {inline_constraints:?}"
            );
            return Ok(queue_name.to_owned());
        }
    }
    anyhow::bail!("missing taskQueueName constraint in {inline_constraints:?}")
}

fn parse_temporal_dynamic_config(raw_yaml: &str) -> anyhow::Result<ParsedDynamicConfig> {
    let mut current_section = "";
    let mut in_constraints_block = false;
    let mut fairness_enabled = false;
    let mut pending_queue: Option<String> = None;
    let mut read_partitions = BTreeMap::<String, u32>::new();
    let mut write_partitions = BTreeMap::<String, u32>::new();

    for yaml_line in raw_yaml.lines() {
        let line_without_comment = yaml_line.split('#').next().unwrap_or("");
        let trimmed_line = line_without_comment.trim();
        if trimmed_line.is_empty() {
            continue;
        }
        if !line_without_comment.starts_with(' ') && trimmed_line.ends_with(':') {
            current_section = trimmed_line.trim_end_matches(':');
            in_constraints_block = false;
            pending_queue = None;
            continue;
        }
        if current_section == "matching.enableFairness"
            && trimmed_line
                .strip_prefix("- value:")
                .is_some_and(|raw_flag| raw_flag.trim() == "true")
        {
            fairness_enabled = true;
        } else if let Some(inline_constraints) = trimmed_line.strip_prefix("- constraints:") {
            let trimmed_constraints = inline_constraints.trim();
            if trimmed_constraints.is_empty() {
                in_constraints_block = true;
            } else {
                in_constraints_block = false;
                pending_queue = Some(parse_task_queue_from_inline_map(trimmed_constraints)?);
            }
        } else if in_constraints_block
            && let Some((constraint_key, constraint_value)) = trimmed_line.split_once(':')
        {
            match constraint_key.trim() {
                "namespace" => {
                    anyhow::bail!(
                        "provider partition rules must apply to all namespaces: {trimmed_line}"
                    );
                }
                "taskQueueName" => {
                    pending_queue = Some(unquote_yaml_scalar(constraint_value).to_owned());
                }
                "value" => {
                    in_constraints_block = false;
                    if let Some(task_queue) = pending_queue.take() {
                        let partition_count: u32 = constraint_value.trim().parse()?;
                        match current_section {
                            "matching.numTaskqueueReadPartitions" => {
                                read_partitions.insert(task_queue, partition_count);
                            }
                            "matching.numTaskqueueWritePartitions" => {
                                write_partitions.insert(task_queue, partition_count);
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        } else if let Some(raw_partition_count) = trimmed_line.strip_prefix("value:")
            && let Some(task_queue) = pending_queue.take()
        {
            in_constraints_block = false;
            let partition_count: u32 = raw_partition_count.trim().parse()?;
            match current_section {
                "matching.numTaskqueueReadPartitions" => {
                    read_partitions.insert(task_queue, partition_count);
                }
                "matching.numTaskqueueWritePartitions" => {
                    write_partitions.insert(task_queue, partition_count);
                }
                _ => {}
            }
        }
    }

    Ok(ParsedDynamicConfig {
        fairness_enabled,
        read_partitions,
        write_partitions,
    })
}

#[test]
fn temporal_dynamic_config_pins_every_provider_queue_to_single_partition() -> anyhow::Result<()> {
    let config_path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docker/temporal/dynamic_config.yaml");
    let dynamic_config_yaml = std::fs::read_to_string(&config_path)
        .with_context(|| format!("read {}", config_path.display()))?;
    let parsed_config = parse_temporal_dynamic_config(&dynamic_config_yaml)?;

    assert!(
        parsed_config.fairness_enabled,
        "matching.enableFairness must be true in dynamic_config.yaml"
    );
    let expected_queues: BTreeMap<String, u32> = PAGE_FETCH_PROVIDERS
        .into_iter()
        .map(|provider| {
            (
                WorkerQueueSpec::Provider(provider).task_queue().to_owned(),
                1,
            )
        })
        .collect();
    assert_eq!(parsed_config.read_partitions, expected_queues);
    assert_eq!(parsed_config.write_partitions, expected_queues);

    // Exercise single-quoted, unquoted, and multiline YAML constraint styles in the parser.
    let sample_yaml = "\
matching.enableFairness:
  - value: true
matching.numTaskqueueReadPartitions:
  - constraints: { taskQueueName: 'provider-mal' }
    value: 1
  - constraints: { taskQueueName: provider-kitsu }
    value: 1
  - constraints:
      taskQueueName: \"provider-anidb\"
    value: 1
";
    let sample_config = parse_temporal_dynamic_config(sample_yaml)?;
    assert!(sample_config.fairness_enabled);
    assert_eq!(
        sample_config.read_partitions,
        BTreeMap::from([
            ("provider-anidb".to_owned(), 1),
            ("provider-kitsu".to_owned(), 1),
            ("provider-mal".to_owned(), 1),
        ])
    );
    let namespaced_yaml = "\
matching.numTaskqueueReadPartitions:
  - constraints: { namespace: 'echora', taskQueueName: 'provider-mal' }
    value: 1
";
    assert!(parse_temporal_dynamic_config(namespaced_yaml).is_err());
    Ok(())
}

#[tokio::test]
async fn settings_open_seed_store_roots_keys_at_url_path_and_refuses_unsupported_store()
-> anyhow::Result<()> {
    let seed_folder =
        std::env::temp_dir().join(format!("echora-seed-store-{}", uuid::Uuid::now_v7()));
    std::fs::create_dir_all(&seed_folder)?;
    let seed_store_url = format!("file://{}", seed_folder.display());
    let seed_store =
        load_settings(&[("SEED_STORE_URL", seed_store_url.as_str())])?.open_seed_store()?;
    seed_store
        .put(
            &object_store::path::Path::from("cleaned_seed.jsonl"),
            b"{}\n".to_vec().into(),
        )
        .await?;
    assert_eq!(
        std::fs::read(seed_folder.join("cleaned_seed.jsonl"))?,
        b"{}\n"
    );
    std::fs::remove_dir_all(&seed_folder)?;

    let unsupported_error = load_settings(&[("SEED_STORE_URL", "s3://echora-seed/cleaning")])?
        .open_seed_store()
        .expect_err("an s3 store needs the aws feature");
    assert!(
        format!("{unsupported_error:#}").contains(
            "SEED_STORE_URL s3://echora-seed/cleaning names a store this build cannot open"
        )
    );
    Ok(())
}

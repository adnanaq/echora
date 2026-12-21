//! Update Service Temporal worker settings, gRPC adapters, observability, and runner.
//!
//! [`UpdateServiceSettings`] reads three groups of settings:
//!
//! - The Temporal connection, through the Temporal SDK's environment configuration:
//!   `TEMPORAL_ADDRESS`, `TEMPORAL_NAMESPACE`, `TEMPORAL_API_KEY`, the `TEMPORAL_TLS*`
//!   variables, or a profile in a `temporal.toml` file. An API key or a TLS setting turns
//!   TLS on, and an address without a scheme gets `https://` when TLS is on, `http://`
//!   otherwise.
//! - Worker Versioning and shutdown drain: `WORKER_VERSIONING_BEHAVIOR`,
//!   `WORKER_DEPLOYMENT_NAME`, `WORKER_BUILD_ID`, and `WORKER_GRACEFUL_SHUTDOWN_SECONDS`.
//! - Downstream gRPC addresses and refresh defaults:
//!   `POSTGRES_SERVICE_ADDRESS`, `ENRICHMENT_SERVICE_ADDRESS`, optional split
//!   `ENRICHMENT_FETCH_SERVICE_ADDRESS` and `ENRICHMENT_MERGE_SERVICE_ADDRESS`,
//!   `REFRESH_AFTER_DAYS`, `MERGE_VERSION`, `MERGE_FIRST_WAIT_MINUTES`,
//!   `BUDGETED_PROVIDERS`, and `ANIDB_DAILY_BUDGET`.
//! - The sweep and other bulk refresh starters: `SWEEP_PAGE_SIZE`,
//!   `ON_DEMAND_REFRESH_AGE_YEARS`, and `MAX_PENDING_BULK_REFRESHES`.
//! - Episode airing tracking: `EPISODE_TRACKING_WINDOW_DAYS`, `EPISODE_RETRY_DAYS`,
//!   `EPISODE_FOLLOW_UP_DAYS`, `EPISODE_DAILY_RETRIES`, and `EPISODE_RETRY_WAIT_HOURS`.
//!
//! Temporal SDK Core OTLP metrics reuse [`common::CommonSettings`] (`OTEL_ENABLED`,
//! `OTEL_ENABLE_METRICS`, `OTEL_EXPORTER_OTLP_ENDPOINT`, and `ENVIRONMENT`) rather than
//! reparsing OpenTelemetry settings.
//!
//! [`run_workers`] connects one Temporal client and lazy gRPC channels to `postgres_service`
//! and `enrichment_service`, creates the daily sweep and 15-minute requested-merge schedules
//! when they are missing, runs one worker per task queue the Update Service owns
//! ([`list_worker_queue_specs`]), and drains every worker cleanly when the shutdown future
//! resolves or any worker stops. [`configure_provider_queues`] applies the authoritative
//! per-provider queue RPS limits to Temporal via `UpdateTaskQueueConfig` during deployment.

mod grpc_clients;

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::future::Future;
use std::num::NonZeroU32;
use std::pin::pin;
use std::str::FromStr as _;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context as _, anyhow, bail, ensure};
use common::{CommonSettings, build_service_attributes};
use echora_domain::{EntityType, Provider};
use futures::future::join_all;
use grpc_clients::build_budgeted_fetch_start_options;
#[doc(inline)]
pub use grpc_clients::{
    FETCH_ERROR_METADATA_KEY, FETCH_ERROR_PROVIDER_BLOCKED, FETCH_ERROR_PROVIDER_ERROR_RESPONSE,
    FETCH_ERROR_PROVIDER_UNREACHABLE, GrpcCatalogueAdapter, MAX_GRPC_MESSAGE_BYTES,
    TemporalWorkflowStarter, build_enrichment_client, build_postgres_client, map_grpc_status,
    map_workflow_start_error, map_workflow_update_with_start_error,
};
use object_store::ObjectStore;
use object_store::prefix::PrefixStore;
use temporal_workflows::{
    BulkRefreshSettings, DEFAULT_ANIDB_DAILY_BUDGET, DEFAULT_BUDGETED_PROVIDERS,
    DEFAULT_EPISODE_DAILY_RETRIES, DEFAULT_EPISODE_FOLLOW_UP_DAYS, DEFAULT_EPISODE_RETRY_DAYS,
    DEFAULT_EPISODE_RETRY_WAIT_HOURS, DEFAULT_EPISODE_TRACKING_WINDOW_DAYS,
    DEFAULT_MAX_PENDING_BULK_REFRESHES, DEFAULT_MERGE_FIRST_WAIT_MINUTES, DEFAULT_MERGE_VERSION,
    DEFAULT_ON_DEMAND_REFRESH_AGE_YEARS, DEFAULT_REFRESH_AFTER_DAYS, DEFAULT_SWEEP_PAGE_SIZE,
    DEFAULT_TEMPORAL_NAMESPACE, EPISODE_TRACKING_TASK_QUEUE, EpisodeTrackingSettings,
    FetchBudgetedPagesInput, FetchBudgetedPagesWorkflow, LoadSeedReleaseInput,
    LoadSeedReleaseWorkflow, PAGE_FETCH_PROVIDERS, REFRESH_TRIGGER_SEARCH_ATTRIBUTE,
    REQUESTED_MERGES_INTERVAL, REQUESTED_MERGES_SCHEDULE_ID, RefreshSettings,
    RequestedMergesWorkflow, SECONDS_PER_MINUTE, SEED_LOAD_WORKFLOW_ID, SWEEP_CATALOGUE_INTERVAL,
    SWEEP_CATALOGUE_SCHEDULE_ID, SweepCatalogueInput, SweepCatalogueWorkflow,
    TRACK_EPISODES_INTERVAL, TRACK_EPISODES_SCHEDULE_ID, TrackEpisodesWorkflow,
    UPDATE_SERVICE_TASK_QUEUE, UpdateServicePorts, UpdateServiceWorkerConfig, WorkerQueueSpec,
    build_budgeted_fetch_workflow_id, build_update_service_worker_options, has_page_fetcher,
    resolve_provider_worker_policy,
};
use temporalio_client::errors::WorkflowStartError;
use temporalio_client::schedules::{
    CreateScheduleOptions, ScheduleAction, ScheduleDescriptionAction, ScheduleError,
    ScheduleOverlapPolicy, ScheduleSpec,
};
use temporalio_client::tonic::{Code, Request};
use temporalio_client::{
    Client, ClientOptions, ConnectionOptions, NamespacedClient, RpcOptions,
    WorkflowIdConflictPolicy, WorkflowStartOptions,
};
use temporalio_common::HasWorkflowDefinition;
use temporalio_common::data_converters::{
    SerializationContextData, TemporalSerializable, WorkflowSerializationContext,
};
use temporalio_common::envconfig::{LoadClientConfigProfileOptions, load_client_config_profile};
use temporalio_common::protos::temporal::api::enums::v1::{IndexedValueType, TaskQueueType};
use temporalio_common::protos::temporal::api::operatorservice::v1::{
    AddSearchAttributesRequest, ListSearchAttributesRequest,
};
use temporalio_common::protos::temporal::api::taskqueue::v1::RateLimit;
use temporalio_common::protos::temporal::api::workflowservice::v1::{
    DescribeNamespaceRequest, UpdateTaskQueueConfigRequest, update_task_queue_config_request,
};
use temporalio_common::telemetry::metrics::CoreMeter;
use temporalio_common::telemetry::{
    OtelCollectorOptions, TelemetryOptions, build_otlp_metric_exporter,
};
use temporalio_common::worker::{VersioningBehavior, WorkerDeploymentVersion};
use temporalio_sdk::runtime::RuntimeOptions;
use temporalio_sdk::{Runtime, Worker, WorkerOptions};
use tokio::sync::watch;
use tonic::transport::Endpoint;
use tracing::{Level, event};
use url::Url;

/// Name this service reports in its traces, metrics and logs.
pub const SERVICE_NAME: &str = "echora-update-service";

/// Default PostgreSQL Service gRPC URL for local development.
const DEFAULT_POSTGRES_SERVICE_ADDRESS: &str = "http://localhost:8004";

/// Default seed store: the seed-cleaning folder the compose files mount into the container.
///
/// `enrichment-service` mounts the same folder at the same path, so the seed load reads the
/// cleaned seed seed cleaning wrote. An S3-compatible store later needs only a new URL.
const DEFAULT_SEED_STORE_URL: &str = "file:///app/data/seed_cleaning";

/// Default Enrichment Service gRPC URL for local development.
const DEFAULT_ENRICHMENT_SERVICE_ADDRESS: &str = "http://localhost:8002";

/// Default graceful shutdown window before Temporal cancels in-flight activities.
///
/// Leaves 10 seconds of headroom inside Docker/Kubernetes' standard 30-second stop timeout
/// so cancelled `refresh_page` activities unwind cleanly before `SIGKILL`.
const DEFAULT_GRACEFUL_SHUTDOWN_SECONDS: u64 = 20;

/// Interval at which Temporal Core pushes OTLP metrics to the collector.
///
/// Matches Prometheus's 15-second scrape interval in `docker/observability/prometheus.yaml`.
const TEMPORAL_OTEL_METRIC_PERIODICITY: Duration = Duration::from_secs(15);

/// Minimal settings required by `update_service configure-queues` to update Temporal queue limits.
///
/// Decoupled from worker-only environment variables (`WORKER_VERSIONING_*`,
/// `POSTGRES_SERVICE_ADDRESS`, `ENRICHMENT_*`) so deployment jobs and operator runs only need
/// Temporal connection settings, `TEMPORAL_NAMESPACE`, and `ANIDB_DAILY_BUDGET`. `Debug` output
/// redacts the Temporal API key.
#[derive(Clone)]
pub struct QueueConfigSettings {
    /// Temporal server connection, including TLS and API key when configured.
    pub connection: ConnectionOptions,
    /// Temporal namespace whose provider task queues are configured.
    pub namespace: String,
    /// Daily `AniDB` request budget pacing `provider-anidb` (`ANIDB_DAILY_BUDGET`, default `200`).
    pub anidb_daily_budget: NonZeroU32,
}

impl QueueConfigSettings {
    /// Loads Temporal queue-configuration settings from the Temporal config file and process env.
    ///
    /// # Errors
    ///
    /// Returns an error if Temporal connection settings or `ANIDB_DAILY_BUDGET` are invalid.
    pub fn from_env() -> anyhow::Result<Self> {
        Self::load(LoadClientConfigProfileOptions::default(), None, |key| {
            std::env::var(key).ok()
        })
    }

    /// Loads Temporal queue-configuration settings from `vars` alone, ignoring config files.
    ///
    /// # Errors
    ///
    /// Returns an error if Temporal connection settings or `ANIDB_DAILY_BUDGET` are invalid.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::collections::HashMap;
    ///
    /// use update_service::QueueConfigSettings;
    ///
    /// let vars = HashMap::from([
    ///     ("TEMPORAL_ADDRESS".to_owned(), "temporal:7233".to_owned()),
    ///     ("WORKER_BUILD_ID".to_owned(), "build-1".to_owned()),
    /// ]);
    /// let settings = QueueConfigSettings::from_vars(&vars)?;
    /// assert_eq!(settings.connection.target.as_str(), "http://temporal:7233/");
    /// assert_eq!(settings.namespace, "echora-dev");
    /// assert_eq!(settings.anidb_daily_budget.get(), 200);
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn from_vars(vars: &HashMap<String, String>) -> anyhow::Result<Self> {
        let profile_options = LoadClientConfigProfileOptions::builder()
            .disable_file(true)
            .build();
        Self::load(profile_options, Some(vars), |key| vars.get(key).cloned())
    }

    fn load(
        profile_options: LoadClientConfigProfileOptions,
        env_vars: Option<&HashMap<String, String>>,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> anyhow::Result<Self> {
        let mut profile =
            load_client_config_profile(profile_options, env_vars).map_err(|config_error| {
                anyhow!("failed to load Temporal client configuration: {config_error}")
            })?;
        let namespace = profile
            .namespace
            .take()
            .filter(|namespace| !namespace.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_TEMPORAL_NAMESPACE.to_owned());
        let connection = ConnectionOptions::try_from(profile).map_err(|config_error| {
            anyhow!("invalid Temporal connection settings: {config_error}")
        })?;
        // The SDK retries an address it cannot parse with `http://` in front, which turns
        // input such as `http://` into a target with a path. A gRPC target has no path.
        ensure!(
            connection.target.path() == "/",
            "invalid Temporal connection settings: TEMPORAL_ADDRESS must be host:port or a URL \
             without a path, got {}",
            connection.target
        );
        let anidb_daily_budget = parse_positive_budget(
            "ANIDB_DAILY_BUDGET",
            find_non_blank(&lookup, "ANIDB_DAILY_BUDGET"),
            DEFAULT_ANIDB_DAILY_BUDGET,
        )?;
        Ok(Self {
            connection,
            namespace,
            anidb_daily_budget,
        })
    }
}

impl fmt::Debug for QueueConfigSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QueueConfigSettings")
            .field("target", &self.connection.target.as_str())
            .field("tls", &self.connection.tls_options.is_some())
            .field(
                "api_key",
                &self.connection.api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("namespace", &self.namespace)
            .field("anidb_daily_budget", &self.anidb_daily_budget)
            .finish_non_exhaustive()
    }
}

/// Settings for connecting Update Service workers to Temporal and downstream gRPC services.
///
/// `Debug` output redacts the Temporal API key.
#[derive(Clone)]
pub struct UpdateServiceSettings {
    /// Temporal server connection, including TLS and API key when configured.
    pub connection: ConnectionOptions,
    /// Temporal namespace the workers poll.
    pub namespace: String,
    /// Worker Deployment name and build ID the workers report.
    pub deployment_version: WorkerDeploymentVersion,
    /// Default versioning behavior, or `None` when Worker Versioning is off.
    pub versioning_behavior: Option<VersioningBehavior>,
    /// PostgreSQL Service gRPC URL (default `http://localhost:8004`).
    pub postgres_service_address: Url,
    /// Default Enrichment Service gRPC URL (default `http://localhost:8002`).
    pub enrichment_service_address: Url,
    /// Enrichment fetch gRPC URL (`ENRICHMENT_FETCH_SERVICE_ADDRESS`, defaults to `enrichment_service_address`).
    pub enrichment_fetch_service_address: Url,
    /// Enrichment merge gRPC URL (`ENRICHMENT_MERGE_SERVICE_ADDRESS`, defaults to `enrichment_service_address`).
    pub enrichment_merge_service_address: Url,
    /// Age in days before a work or page counts as due (`REFRESH_AFTER_DAYS`, default `7`).
    pub refresh_after_days: i64,
    /// Current mapping/merge code version (`MERGE_VERSION`, default `1`).
    pub merge_version: i32,
    /// Wait after the first stored page before merging (`MERGE_FIRST_WAIT_MINUTES`, default `10`).
    pub merge_first_wait_minutes: u64,
    /// Daily `AniDB` request budget pacing `provider-anidb` (`ANIDB_DAILY_BUDGET`, default `200`).
    pub anidb_daily_budget: NonZeroU32,
    /// Providers whose pages refreshes never fetch (`BUDGETED_PROVIDERS`, default `anidb`).
    pub budgeted_providers: BTreeSet<Provider>,
    /// Page size, on-demand age and pending cap of the sweep and other bulk refresh starters.
    pub bulk_refresh_settings: BulkRefreshSettings,
    /// Window, retry, and follow-up settings for episode airing tracking.
    pub episode_tracking_settings: EpisodeTrackingSettings,
    /// Where the seed load reads the cleaned seed and writes its plan (`SEED_STORE_URL`,
    /// default `file:///app/data/seed_cleaning`).
    pub seed_store_url: Url,
    /// Grace period before in-flight activities receive cancellation on worker shutdown.
    pub graceful_shutdown_period: Duration,
}

impl UpdateServiceSettings {
    /// Loads settings from process environment variables and `temporal.toml`.
    ///
    /// # Errors
    ///
    /// Returns an error under the same conditions as [`Self::from_vars`], or if
    /// the `temporal.toml` file cannot be read.
    pub fn from_env() -> anyhow::Result<Self> {
        Self::load(LoadClientConfigProfileOptions::default(), None, |key| {
            std::env::var(key).ok()
        })
    }

    /// Loads settings from `vars` only, ignoring the process environment.
    ///
    /// No `temporal.toml` file is read, so the result depends only on `vars`.
    /// Blank values count as unset, except `TEMPORAL_ADDRESS`, which the
    /// Temporal SDK rejects when blank.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    ///
    /// - `TEMPORAL_ADDRESS` is blank or not a `host:port` address or URL without
    ///   a path, or the TLS variables are inconsistent (a client certificate without its key);
    /// - `WORKER_VERSIONING_BEHAVIOR` is not `pinned` or `auto_upgrade`, or only one of
    ///   `WORKER_BUILD_ID` and `WORKER_VERSIONING_BEHAVIOR` is set;
    /// - `POSTGRES_SERVICE_ADDRESS`, `ENRICHMENT_SERVICE_ADDRESS`,
    ///   `ENRICHMENT_FETCH_SERVICE_ADDRESS`, or `ENRICHMENT_MERGE_SERVICE_ADDRESS` is not a
    ///   valid URL without a path;
    /// - `REFRESH_AFTER_DAYS`, `MERGE_VERSION`, `MERGE_FIRST_WAIT_MINUTES`,
    ///   `ANIDB_DAILY_BUDGET`, or `WORKER_GRACEFUL_SHUTDOWN_SECONDS` is not a valid
    ///   positive/non-negative integer;
    /// - `BUDGETED_PROVIDERS` names an unknown provider;
    /// - `SWEEP_PAGE_SIZE` is outside `1..=1000`, `ON_DEMAND_REFRESH_AGE_YEARS` is above
    ///   `1000`, or `MAX_PENDING_BULK_REFRESHES` is `0`;
    /// - `EPISODE_TRACKING_WINDOW_DAYS`, `EPISODE_RETRY_DAYS`, `EPISODE_FOLLOW_UP_DAYS`,
    ///   `EPISODE_DAILY_RETRIES`, or `EPISODE_RETRY_WAIT_HOURS` is malformed or out of range;
    /// - `SEED_STORE_URL` is not a URL of a store `object_store` knows, such as `file://` or
    ///   `s3://`.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::collections::HashMap;
    ///
    /// use update_service::UpdateServiceSettings;
    ///
    /// let vars = HashMap::from([("TEMPORAL_ADDRESS".to_owned(), "temporal:7233".to_owned())]);
    /// let settings = UpdateServiceSettings::from_vars(&vars)?;
    /// assert_eq!(settings.connection.target.as_str(), "http://temporal:7233/");
    /// assert_eq!(settings.namespace, "echora-dev");
    /// assert_eq!(settings.versioning_behavior, None);
    /// assert_eq!(settings.postgres_service_address.as_str(), "http://localhost:8004/");
    /// # Ok::<(), anyhow::Error>(())
    /// ```
    pub fn from_vars(vars: &HashMap<String, String>) -> anyhow::Result<Self> {
        let profile_options = LoadClientConfigProfileOptions::builder()
            .disable_file(true)
            .build();
        Self::load(profile_options, Some(vars), |key| vars.get(key).cloned())
    }

    fn load(
        profile_options: LoadClientConfigProfileOptions,
        env_vars: Option<&HashMap<String, String>>,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> anyhow::Result<Self> {
        let queue_settings = QueueConfigSettings::load(profile_options, env_vars, &lookup)?;
        let (deployment_version, versioning_behavior) = load_worker_versioning(&lookup)?;

        let postgres_service_address = parse_grpc_endpoint_url(
            "POSTGRES_SERVICE_ADDRESS",
            find_non_blank(&lookup, "POSTGRES_SERVICE_ADDRESS")
                .as_deref()
                .unwrap_or(DEFAULT_POSTGRES_SERVICE_ADDRESS),
        )?;
        let enrichment_service_address = parse_grpc_endpoint_url(
            "ENRICHMENT_SERVICE_ADDRESS",
            find_non_blank(&lookup, "ENRICHMENT_SERVICE_ADDRESS")
                .as_deref()
                .unwrap_or(DEFAULT_ENRICHMENT_SERVICE_ADDRESS),
        )?;
        let enrichment_fetch_service_address = parse_optional_grpc_endpoint_url(
            &lookup,
            "ENRICHMENT_FETCH_SERVICE_ADDRESS",
            &enrichment_service_address,
        )?;
        let enrichment_merge_service_address = parse_optional_grpc_endpoint_url(
            &lookup,
            "ENRICHMENT_MERGE_SERVICE_ADDRESS",
            &enrichment_service_address,
        )?;

        let refresh_after_days = parse_min_int(
            "REFRESH_AFTER_DAYS",
            find_non_blank(&lookup, "REFRESH_AFTER_DAYS"),
            DEFAULT_REFRESH_AFTER_DAYS,
            1,
        )?;
        let merge_version = parse_min_int(
            "MERGE_VERSION",
            find_non_blank(&lookup, "MERGE_VERSION"),
            DEFAULT_MERGE_VERSION,
            1,
        )?;
        let merge_first_wait_minutes = parse_min_int(
            "MERGE_FIRST_WAIT_MINUTES",
            find_non_blank(&lookup, "MERGE_FIRST_WAIT_MINUTES"),
            DEFAULT_MERGE_FIRST_WAIT_MINUTES,
            0,
        )?;
        let graceful_shutdown_seconds = parse_min_int(
            "WORKER_GRACEFUL_SHUTDOWN_SECONDS",
            find_non_blank(&lookup, "WORKER_GRACEFUL_SHUTDOWN_SECONDS"),
            DEFAULT_GRACEFUL_SHUTDOWN_SECONDS,
            0,
        )?;
        let budgeted_providers = parse_budgeted_providers(lookup("BUDGETED_PROVIDERS"))?;
        let bulk_refresh_settings = load_bulk_refresh_settings(&lookup)?;
        let episode_tracking_settings = load_episode_tracking_settings(&lookup)?;
        let seed_store_url = parse_seed_store_url(
            find_non_blank(&lookup, "SEED_STORE_URL")
                .as_deref()
                .unwrap_or(DEFAULT_SEED_STORE_URL),
        )?;

        Ok(Self {
            connection: queue_settings.connection,
            namespace: queue_settings.namespace,
            deployment_version,
            versioning_behavior,
            postgres_service_address,
            enrichment_service_address,
            enrichment_fetch_service_address,
            enrichment_merge_service_address,
            refresh_after_days,
            merge_version,
            merge_first_wait_minutes,
            anidb_daily_budget: queue_settings.anidb_daily_budget,
            budgeted_providers,
            bulk_refresh_settings,
            episode_tracking_settings,
            seed_store_url,
            graceful_shutdown_period: Duration::from_secs(graceful_shutdown_seconds),
        })
    }

    /// Opens the seed store `SEED_STORE_URL` names, rooted at its path.
    ///
    /// `object_store::parse_url` picks the store from the scheme and returns the path inside
    /// it, and `PrefixStore` roots every key there, so the seed load names files by key only.
    ///
    /// # Errors
    ///
    /// Returns an error naming the URL when this build cannot open its store, such as an
    /// `s3://` URL without the `object_store` `aws` feature.
    pub fn open_seed_store(&self) -> anyhow::Result<Arc<dyn ObjectStore>> {
        let (seed_store, store_path) =
            object_store::parse_url(&self.seed_store_url).with_context(|| {
                format!(
                    "SEED_STORE_URL {} names a store this build cannot open; file:// needs \
                     the object_store fs feature and s3:// its aws feature",
                    self.seed_store_url
                )
            })?;
        Ok(Arc::new(PrefixStore::new(seed_store, store_path)))
    }

    /// Returns the Temporal queue-configuration subset of these settings.
    #[must_use]
    pub fn to_queue_config_settings(&self) -> QueueConfigSettings {
        QueueConfigSettings {
            connection: self.connection.clone(),
            namespace: self.namespace.clone(),
            anidb_daily_budget: self.anidb_daily_budget,
        }
    }

    /// Returns the worker refresh policy settings passed into Update Service activities.
    ///
    /// # Panics
    ///
    /// Panics if `refresh_after_days < 1` or `merge_version < 1` (impossible for instances
    /// loaded through [`Self::from_env`] or [`Self::from_vars`]).
    #[must_use]
    pub fn refresh_settings(&self) -> RefreshSettings {
        RefreshSettings::new()
            .with_refresh_after_days(self.refresh_after_days)
            .with_merge_version(self.merge_version)
            .with_merge_first_wait_seconds(
                self.merge_first_wait_minutes
                    .saturating_mul(SECONDS_PER_MINUTE),
            )
            .with_budgeted_providers(self.budgeted_providers.iter().copied())
    }
}

impl fmt::Debug for UpdateServiceSettings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpdateServiceSettings")
            .field("target", &self.connection.target.as_str())
            .field("tls", &self.connection.tls_options.is_some())
            .field(
                "api_key",
                &self.connection.api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("namespace", &self.namespace)
            .field("deployment_version", &self.deployment_version)
            .field("versioning_behavior", &self.versioning_behavior)
            .field(
                "postgres_service_address",
                &self.postgres_service_address.as_str(),
            )
            .field(
                "enrichment_service_address",
                &self.enrichment_service_address.as_str(),
            )
            .field(
                "enrichment_fetch_service_address",
                &self.enrichment_fetch_service_address.as_str(),
            )
            .field(
                "enrichment_merge_service_address",
                &self.enrichment_merge_service_address.as_str(),
            )
            .field("refresh_after_days", &self.refresh_after_days)
            .field("merge_version", &self.merge_version)
            .field("merge_first_wait_minutes", &self.merge_first_wait_minutes)
            .field("anidb_daily_budget", &self.anidb_daily_budget)
            .field("budgeted_providers", &self.budgeted_providers)
            .field("bulk_refresh_settings", &self.bulk_refresh_settings)
            .field("episode_tracking_settings", &self.episode_tracking_settings)
            .field("seed_store_url", &self.seed_store_url.as_str())
            .field("graceful_shutdown_period", &self.graceful_shutdown_period)
            .finish_non_exhaustive()
    }
}

/// Lists every task queue the Update Service polls, `update-service` and `episode-tracking` first.
///
/// One provider queue follows for each provider in [`PAGE_FETCH_PROVIDERS`], in that order.
///
/// `agent-service` is left out, since `agent_service` polls it.
///
/// # Examples
///
/// ```
/// use temporal_workflows::{PAGE_FETCH_PROVIDERS, WorkerQueueSpec};
/// use update_service::list_worker_queue_specs;
///
/// let specs = list_worker_queue_specs();
/// assert_eq!(specs.len(), 2 + PAGE_FETCH_PROVIDERS.len());
/// assert_eq!(specs[0], WorkerQueueSpec::UpdateService);
/// assert_eq!(specs[1], WorkerQueueSpec::EpisodeTracking);
/// ```
#[must_use]
pub fn list_worker_queue_specs() -> Vec<WorkerQueueSpec> {
    let mut specs = Vec::with_capacity(2 + PAGE_FETCH_PROVIDERS.len());
    specs.push(WorkerQueueSpec::UpdateService);
    specs.push(WorkerQueueSpec::EpisodeTracking);
    specs.extend(
        PAGE_FETCH_PROVIDERS
            .into_iter()
            .map(WorkerQueueSpec::Provider),
    );
    specs
}

/// Builds Temporal SDK `RuntimeOptions`, wiring OTLP metrics from [`CommonSettings`].
///
/// Leaves Temporal Core logging disabled so logs flow through the global `tracing` subscriber
/// installed by `common::init_telemetry`.
///
/// # Errors
///
/// Returns an error if the OTLP endpoint URL is invalid or the OTLP metric exporter cannot be
/// constructed.
pub fn build_runtime_options(common_settings: &CommonSettings) -> anyhow::Result<RuntimeOptions> {
    if !(common_settings.observability.otel_enabled
        && common_settings.observability.otel_enable_metrics)
    {
        return Ok(RuntimeOptions::default());
    }
    let endpoint = parse_grpc_endpoint_url(
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        &common_settings.observability.otel_exporter_otlp_endpoint,
    )?;
    let global_tags = build_service_attributes(SERVICE_NAME, &common_settings.environment);
    let collector_options = OtelCollectorOptions::builder()
        .url(endpoint)
        .global_tags(global_tags)
        .metric_periodicity(TEMPORAL_OTEL_METRIC_PERIODICITY)
        .use_seconds_for_durations(true)
        .build();
    let core_meter: Arc<dyn CoreMeter> = Arc::new(
        build_otlp_metric_exporter(collector_options)
            .context("failed to build Temporal SDK OTLP metric exporter")?,
    );
    let telemetry_options = TelemetryOptions::builder().metrics(core_meter).build();
    RuntimeOptions::builder()
        .telemetry_options(telemetry_options)
        .build()
        .map_err(|err| anyhow!("invalid Temporal SDK runtime options: {err}"))
}

/// Builds worker options for every task queue the Update Service polls.
///
/// The options come back in the order of [`list_worker_queue_specs`].
///
/// # Errors
///
/// Returns an error if Temporal workflow registration fails for any queue.
///
/// # Examples
///
/// ```
/// # #[cfg(feature = "test-util")]
/// # fn example() -> anyhow::Result<()> {
/// use std::collections::HashMap;
///
/// use temporal_workflows::{PAGE_FETCH_PROVIDERS, UpdateServicePorts};
/// use update_service::{UpdateServiceSettings, build_all_worker_options};
///
/// let settings = UpdateServiceSettings::from_vars(&HashMap::new())?;
/// let options = build_all_worker_options(&settings, &UpdateServicePorts::noop())?;
/// assert_eq!(options.len(), 2 + PAGE_FETCH_PROVIDERS.len());
/// # Ok(())
/// # }
/// ```
pub fn build_all_worker_options(
    settings: &UpdateServiceSettings,
    ports: &UpdateServicePorts,
) -> anyhow::Result<Vec<WorkerOptions>> {
    let config = UpdateServiceWorkerConfig {
        deployment_version: settings.deployment_version.clone(),
        versioning_behavior: settings.versioning_behavior,
        graceful_shutdown_period: Some(settings.graceful_shutdown_period),
        ports: ports.clone(),
        refresh_settings: settings.refresh_settings(),
        bulk_refresh_settings: settings.bulk_refresh_settings,
        episode_tracking_settings: settings.episode_tracking_settings.clone(),
        anidb_daily_budget: settings.anidb_daily_budget,
    };
    list_worker_queue_specs()
        .into_iter()
        .map(|spec| {
            build_update_service_worker_options(spec, &config)
                .with_context(|| format!("failed to build worker options for {spec}"))
        })
        .collect()
}

/// Runs one worker per Update Service task queue until shutdown.
///
/// Every worker shares one Temporal client and lazy gRPC channels to `postgres_service`
/// and `enrichment_service`. When `shutdown` resolves, or any worker stops on its own,
/// every worker stops polling, drains in-flight tasks (cancelling activities after
/// `graceful_shutdown_period`), and releases its slots on the server before returning.
/// A `shutdown` that resolves while the workers are still starting ends startup at once
/// and returns `Ok`.
///
/// # Errors
///
/// Returns an error if the Temporal runtime or connection fails, the namespace does not
/// exist, the `RefreshTrigger` search attribute has the wrong type or cannot be created,
/// a schedule cannot be created, a worker cannot be created, or any worker fails while
/// running.
///
/// # Examples
///
/// ```no_run
/// use common::CommonSettings;
/// use update_service::{UpdateServiceSettings, run_workers};
///
/// # async fn example() -> anyhow::Result<()> {
/// let common_settings = CommonSettings::from_env()?;
/// let settings = UpdateServiceSettings::from_env()?;
/// run_workers(&settings, &common_settings, async {
///     let _ = tokio::signal::ctrl_c().await;
/// })
/// .await?;
/// # Ok(())
/// # }
/// ```
pub async fn run_workers<F>(
    settings: &UpdateServiceSettings,
    common_settings: &CommonSettings,
    shutdown: F,
) -> anyhow::Result<()>
where
    F: Future<Output = ()>,
{
    let specs = list_worker_queue_specs();
    let mut shutdown = pin!(shutdown);
    let runtime_options = build_runtime_options(common_settings)?;
    let runtime = Runtime::from_current_tokio(runtime_options)?;
    let workers = tokio::select! {
        started_workers = start_workers(settings, &runtime) => started_workers?,
        () = &mut shutdown => {
            event!(
                name: "update_service.workers.startup_cancelled",
                Level::INFO,
                "shutdown signal received before Temporal workers started",
            );
            return Ok(());
        }
    };

    event!(
        name: "update_service.workers.starting",
        Level::INFO,
        temporal.address = %settings.connection.target,
        temporal.namespace = %settings.namespace,
        worker.deployment_name = %settings.deployment_version.deployment_name,
        worker.build_id = %settings.deployment_version.build_id,
        worker.count = workers.len(),
        "starting {{worker.count}} Temporal workers on {{temporal.address}}",
    );

    let (stop_sender, stop_receiver) = watch::channel(false);
    let worker_runs = workers.into_iter().map(|worker| {
        let mut worker_stop_receiver = stop_receiver.clone();
        let stop_sender = &stop_sender;
        async move {
            let run_outcome = worker
                .run_until(async move {
                    let _ = worker_stop_receiver
                        .wait_for(|is_stopping| *is_stopping)
                        .await;
                })
                .await;
            stop_sender.send_replace(true);
            run_outcome
        }
    });
    let mut shutdown_stop_receiver = stop_receiver.clone();
    let stop_on_shutdown = async {
        tokio::select! {
            () = &mut shutdown => {
                event!(
                    name: "update_service.workers.draining",
                    Level::INFO,
                    "shutdown signal received; draining Temporal workers",
                );
                stop_sender.send_replace(true);
            }
            _ = shutdown_stop_receiver.wait_for(|is_stopping| *is_stopping) => {}
        }
    };

    let (run_outcomes, ()) = tokio::join!(join_all(worker_runs), stop_on_shutdown);
    for (spec, run_outcome) in specs.into_iter().zip(run_outcomes) {
        run_outcome.with_context(|| format!("Temporal worker for {spec} failed"))?;
    }
    Ok(())
}

/// Result of applying a server-side RPS limit to one provider activity task queue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfiguredProviderQueue {
    /// Provider whose activity task queue was configured.
    pub provider: Provider,
    /// Temporal activity task queue name (`provider-<name>`).
    pub task_queue: &'static str,
    /// Activities-per-second limit confirmed by Temporal's `UpdateTaskQueueConfigResponse`.
    pub queue_rps_limit: f32,
}

impl fmt::Display for ConfiguredProviderQueue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} rps", self.task_queue, self.queue_rps_limit)
    }
}

/// Applies authoritative per-provider queue RPS limits to Temporal via `UpdateTaskQueueConfig`.
///
/// Connects using `settings`, verifies the namespace exists, and configures every provider
/// activity task queue in [`PAGE_FETCH_PROVIDERS`]. Fairness weight overrides are left unset
/// so workflow-supplied [`temporal_workflows::build_priority`] weights apply by default while
/// operators can still override weights live with `temporal task-queue config set`.
///
/// # Errors
///
/// Returns an error if the Temporal connection fails, the namespace does not exist, or any
/// `UpdateTaskQueueConfig` RPC fails.
///
/// # Examples
///
/// ```no_run
/// use update_service::{QueueConfigSettings, configure_provider_queues};
///
/// # async fn example() -> anyhow::Result<()> {
/// let settings = QueueConfigSettings::from_env()?;
/// let configured = configure_provider_queues(&settings).await?;
/// assert!(!configured.is_empty());
/// # Ok(())
/// # }
/// ```
pub async fn configure_provider_queues(
    settings: &QueueConfigSettings,
) -> anyhow::Result<Vec<ConfiguredProviderQueue>> {
    let client = connect_temporal_client(&settings.connection, &settings.namespace).await?;
    configure_provider_queues_with_client(&client, &settings.namespace, settings.anidb_daily_budget)
        .await
}

/// Starts `LoadSeedReleaseWorkflow` under `SEED_LOAD_WORKFLOW_ID` with `FAIL` conflict policy.
///
/// Connects using `settings` and delegates to [`start_seed_load_with_client`], refusing to start
/// a second load while one is already running.
///
/// # Errors
///
/// Returns an error if `seed_key` or `seed_sha256` is malformed, if connecting to Temporal fails,
/// or if `seed-release` is already running.
pub async fn start_seed_load(
    settings: &QueueConfigSettings,
    seed_key: impl Into<String>,
    seed_sha256: impl Into<String>,
) -> anyhow::Result<String> {
    let client = connect_temporal_client(&settings.connection, &settings.namespace).await?;
    start_seed_load_with_client(&client, seed_key, seed_sha256).await
}

/// Starts `LoadSeedReleaseWorkflow` using an existing Temporal `client`.
///
/// Always uses [`SEED_LOAD_WORKFLOW_ID`] and [`WorkflowIdConflictPolicy::Fail`] so a concurrent
/// second seed load is rejected instead of silently attaching to the running one.
///
/// # Errors
///
/// Returns an error if `seed_key` is blank, `seed_sha256` is not 64 hex characters, or Temporal
/// rejects the start (including when `seed-release` is already running).
pub async fn start_seed_load_with_client(
    client: &Client,
    seed_key: impl Into<String>,
    seed_sha256: impl Into<String>,
) -> anyhow::Result<String> {
    let given_seed_key = seed_key.into();
    let seed_key = given_seed_key.trim().to_owned();
    if seed_key.is_empty() {
        bail!(
            "seed_key {given_seed_key:?} is blank; pass the cleaned seed's key in the seed store, \
             such as cleaned_seed.jsonl"
        );
    }
    let given_seed_sha256 = seed_sha256.into();
    let seed_sha256 = given_seed_sha256.trim().to_ascii_lowercase();
    if seed_sha256.len() != 64 || !seed_sha256.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        bail!("seed_sha256 must be a 64-character hex SHA-256 digest, got {given_seed_sha256:?}");
    }
    let handle = client
        .start_workflow(
            LoadSeedReleaseWorkflow::run,
            LoadSeedReleaseInput {
                seed_key,
                seed_sha256,
                plan: None,
                next_item: 0,
                next_byte_offset: 0,
                refreshes_started: 0,
            },
            WorkflowStartOptions::new(UPDATE_SERVICE_TASK_QUEUE, SEED_LOAD_WORKFLOW_ID)
                .id_conflict_policy(WorkflowIdConflictPolicy::Fail)
                .build(),
        )
        .await
        .map_err(|err| {
            #[expect(
                clippy::wildcard_enum_match_arm,
                reason = "WorkflowStartError is #[non_exhaustive]"
            )]
            match err {
                WorkflowStartError::AlreadyStarted { run_id, .. } => anyhow!(
                    "seed load workflow {SEED_LOAD_WORKFLOW_ID:?} is already running as run {}; \
                     wait for it to finish before starting another load",
                    run_id.as_deref().unwrap_or("unknown")
                ),
                other => anyhow::Error::new(other)
                    .context(format!("failed to start {SEED_LOAD_WORKFLOW_ID:?}")),
            }
        })?;
    Ok(handle.run_id().map_or_else(String::new, ToOwned::to_owned))
}

/// Applies per-provider activity queue RPS limits using an existing Temporal `client`.
///
/// Idempotent: re-running updates each `provider-<name>` queue in [`PAGE_FETCH_PROVIDERS`]
/// to its policy rate limit from [`resolve_provider_worker_policy`].
///
/// # Errors
///
/// Returns an error if any `UpdateTaskQueueConfig` RPC fails or returns no queue rate limit.
///
/// # Examples
///
/// ```no_run
/// use temporal_workflows::{DEFAULT_ANIDB_DAILY_BUDGET, DEFAULT_TEMPORAL_NAMESPACE};
/// use temporalio_client::Client;
/// use update_service::configure_provider_queues_with_client;
///
/// # async fn example(client: &Client) -> anyhow::Result<()> {
/// let configured = configure_provider_queues_with_client(
///     client,
///     DEFAULT_TEMPORAL_NAMESPACE,
///     DEFAULT_ANIDB_DAILY_BUDGET,
/// )
/// .await?;
/// assert!(!configured.is_empty());
/// # Ok(())
/// # }
/// ```
pub async fn configure_provider_queues_with_client(
    client: &Client,
    namespace: impl AsRef<str>,
    anidb_daily_budget: NonZeroU32,
) -> anyhow::Result<Vec<ConfiguredProviderQueue>> {
    let namespace = namespace.as_ref();
    let mut workflow_service = client.connection().workflow_service();
    let identity = format!(
        "update-service-configure-queues@{}",
        env!("CARGO_PKG_VERSION")
    );
    let mut configured_queues = Vec::with_capacity(PAGE_FETCH_PROVIDERS.len());

    for provider in PAGE_FETCH_PROVIDERS {
        let task_queue = WorkerQueueSpec::Provider(provider).task_queue();
        let policy = resolve_provider_worker_policy(provider, anidb_daily_budget);
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Temporal RateLimit proto represents requests_per_second as f32"
        )]
        let requests_per_second = policy.queue_rps_limit as f32;
        let rate_limit_reason = policy.rate_limit_reason.into_owned();

        let update_response = workflow_service
            .update_task_queue_config(Request::new(UpdateTaskQueueConfigRequest {
                namespace: namespace.to_owned(),
                identity: identity.clone(),
                task_queue: task_queue.to_owned(),
                task_queue_type: i32::from(TaskQueueType::Activity),
                update_queue_rate_limit: Some(update_task_queue_config_request::RateLimitUpdate {
                    rate_limit: Some(RateLimit {
                        requests_per_second,
                    }),
                    reason: rate_limit_reason.clone(),
                }),
                ..UpdateTaskQueueConfigRequest::default()
            }))
            .await
            .with_context(|| {
                format!(
                    "failed to configure Temporal activity rate limit ({requests_per_second} rps) \
                     for {task_queue} in namespace {namespace}"
                )
            })?
            .into_inner();

        let applied_rps = update_response
            .config
            .and_then(|queue_config| queue_config.queue_rate_limit)
            .and_then(|rate_limit_config| rate_limit_config.rate_limit)
            .map(|rate_limit| rate_limit.requests_per_second)
            .ok_or_else(|| {
                anyhow!(
                    "Temporal UpdateTaskQueueConfig response for {task_queue} in namespace \
                     {namespace} omitted queue_rate_limit (requested {requests_per_second} rps)"
                )
            })?;

        event!(
            name: "update_service.provider_queue.configured",
            Level::INFO,
            temporal.namespace = namespace,
            temporal.task_queue = task_queue,
            provider = provider.as_str(),
            queue.rps_limit = f64::from(applied_rps),
            queue.rate_limit_reason = rate_limit_reason.as_str(),
            "configured Temporal activity rate limit on {{temporal.task_queue}} \
             in {{temporal.namespace}} for {{provider}} \
             ({{queue.rps_limit}} rps: {{queue.rate_limit_reason}})",
        );

        configured_queues.push(ConfiguredProviderQueue {
            provider,
            task_queue,
            queue_rps_limit: applied_rps,
        });
    }

    event!(
        name: "update_service.provider_queues.configured",
        Level::INFO,
        temporal.namespace = namespace,
        provider_queue.count = configured_queues.len(),
        anidb.daily_budget = anidb_daily_budget.get(),
        "configured {{provider_queue.count}} provider activity queues in {{temporal.namespace}} \
         (anidb daily budget {{anidb.daily_budget}})",
    );

    Ok(configured_queues)
}

/// Connects to Temporal and verifies that `namespace` exists.
async fn connect_temporal_client(
    connection: &ConnectionOptions,
    namespace: &str,
) -> anyhow::Result<Client> {
    let client = Client::connect(
        connection.clone(),
        ClientOptions::new(namespace.to_owned()).build(),
    )
    .await
    .with_context(|| format!("failed to connect to Temporal at {}", connection.target))?;
    // Verify the namespace up front before listing search attributes, creating workers,
    // or configuring queues so a misspelled namespace fails fast with a clear message.
    client
        .connection()
        .workflow_service()
        .describe_namespace(Request::new(DescribeNamespaceRequest {
            namespace: namespace.to_owned(),
            ..DescribeNamespaceRequest::default()
        }))
        .await
        .with_context(|| format!("Temporal namespace {namespace} is not available"))?;
    Ok(client)
}

/// Connects to Temporal, verifies the namespace and search attribute, and builds all workers.
async fn start_workers(
    settings: &UpdateServiceSettings,
    runtime: &Runtime,
) -> anyhow::Result<Vec<Worker>> {
    let client = connect_temporal_client(&settings.connection, &settings.namespace).await?;
    register_refresh_trigger_attribute(&client, &settings.namespace).await?;
    create_or_update_schedules(&client).await?;

    let postgres_channel = Endpoint::from_shared(settings.postgres_service_address.to_string())
        .context("invalid POSTGRES_SERVICE_ADDRESS endpoint")?
        .connect_lazy();
    let fetch_channel =
        Endpoint::from_shared(settings.enrichment_fetch_service_address.to_string())
            .context("invalid ENRICHMENT_FETCH_SERVICE_ADDRESS endpoint")?
            .connect_lazy();
    let merge_channel =
        if settings.enrichment_merge_service_address == settings.enrichment_fetch_service_address {
            fetch_channel.clone()
        } else {
            Endpoint::from_shared(settings.enrichment_merge_service_address.to_string())
                .context("invalid ENRICHMENT_MERGE_SERVICE_ADDRESS endpoint")?
                .connect_lazy()
        };
    let catalogue_adapter = GrpcCatalogueAdapter::with_split_enrichment(
        build_postgres_client(postgres_channel),
        build_enrichment_client(fetch_channel),
        build_enrichment_client(merge_channel),
    );
    start_budgeted_fetchers(&client, &settings.budgeted_providers).await?;
    let ports = UpdateServicePorts::new(
        catalogue_adapter.clone(),
        TemporalWorkflowStarter::new(client.clone()),
    )
    .with_seed_load(catalogue_adapter, settings.open_seed_store()?);
    let worker_options = build_all_worker_options(settings, &ports)?;

    worker_options
        .into_iter()
        .map(|options| Worker::new(runtime, client.clone(), options))
        .collect::<Result<Vec<_>, _>>()
        .context("failed to create Temporal workers")
}

/// Starts the budgeted fetcher of each provider, or joins the one already running.
///
/// The fetcher runs under a fixed workflow ID so refreshes can signal it, which a schedule
/// cannot give it, since Temporal appends the start time to a scheduled workflow's ID. A
/// provider whose work pages have no fetcher is skipped and logged, since no worker would
/// take its fetches. A fetcher of a provider that is no longer budgeted ends by itself.
///
/// # Errors
///
/// Returns an error naming the provider if Temporal refuses to start its fetcher.
///
/// # Examples
///
/// ```no_run
/// use echora_domain::Provider;
/// use temporalio_client::Client;
/// use update_service::start_budgeted_fetchers;
///
/// # async fn example(client: &Client) -> anyhow::Result<()> {
/// start_budgeted_fetchers(client, &[Provider::AniDb].into()).await?;
/// # Ok(())
/// # }
/// ```
pub async fn start_budgeted_fetchers(
    client: &Client,
    budgeted_providers: &BTreeSet<Provider>,
) -> anyhow::Result<()> {
    for &provider in budgeted_providers {
        if !has_page_fetcher(provider, EntityType::Anime) {
            event!(
                name: "update_service.budgeted_fetch.provider_skipped",
                Level::WARN,
                provider = provider.as_str(),
                "BUDGETED_PROVIDERS names {{provider}}, whose work pages have no fetcher yet; no budgeted fetcher is started for it",
            );
            continue;
        }
        client
            .start_workflow(
                FetchBudgetedPagesWorkflow::run,
                FetchBudgetedPagesInput::new(provider),
                build_budgeted_fetch_start_options(provider),
            )
            .await
            .with_context(|| {
                format!(
                    "failed to start the budgeted fetcher of {provider} as workflow {:?}",
                    build_budgeted_fetch_workflow_id(provider)
                )
            })?;
    }
    Ok(())
}

/// Creates the `RefreshTrigger` keyword search attribute when the namespace lacks it.
///
/// Temporal's databases can be lost, so the Update Service recreates what its
/// workflows need instead of relying on server setup. A second replica creating
/// the attribute at the same moment gets `ALREADY_EXISTS`, which counts as done.
async fn register_refresh_trigger_attribute(
    client: &Client,
    namespace: &str,
) -> anyhow::Result<()> {
    let mut operator_service = client.connection().operator_service();
    let listed_attributes = operator_service
        .list_search_attributes(Request::new(ListSearchAttributesRequest {
            namespace: namespace.to_owned(),
        }))
        .await
        .with_context(|| format!("failed to list search attributes of {namespace}"))?
        .into_inner();
    let keyword_type = i32::from(IndexedValueType::Keyword);
    match listed_attributes
        .custom_attributes
        .get(REFRESH_TRIGGER_SEARCH_ATTRIBUTE)
    {
        Some(&attribute_type) if attribute_type == keyword_type => return Ok(()),
        Some(&attribute_type) => bail!(
            "search attribute {REFRESH_TRIGGER_SEARCH_ATTRIBUTE} in {namespace} has type \
             {:?}, expected Keyword",
            IndexedValueType::try_from(attribute_type).unwrap_or(IndexedValueType::Unspecified)
        ),
        None => {}
    }
    let add_outcome = operator_service
        .add_search_attributes(Request::new(AddSearchAttributesRequest {
            search_attributes: HashMap::from([(
                REFRESH_TRIGGER_SEARCH_ATTRIBUTE.to_owned(),
                keyword_type,
            )]),
            namespace: namespace.to_owned(),
        }))
        .await;
    match add_outcome {
        Ok(_) => {
            event!(
                name: "update_service.search_attribute.created",
                Level::INFO,
                temporal.namespace = namespace,
                search_attribute.name = REFRESH_TRIGGER_SEARCH_ATTRIBUTE,
                "created search attribute {{search_attribute.name}} in {{temporal.namespace}}",
            );
            Ok(())
        }
        Err(status) if status.code() == Code::AlreadyExists => Ok(()),
        Err(status) => Err(anyhow::Error::from(status).context(format!(
            "failed to create search attribute {REFRESH_TRIGGER_SEARCH_ATTRIBUTE} in {namespace}"
        ))),
    }
}

/// Creates the daily sweep and 15-minute requested-merge schedules, or brings existing ones up to date.
///
/// Temporal's databases can be lost, so the Update Service recreates its schedules instead of
/// relying on server setup. A schedule that exists gets this build's action, interval and
/// overlap policy when any differs, so a changed interval or workflow input reaches schedules
/// created by an older build. Everything else stays: an update starts from the described schedule, so an
/// operator's pause and its note survive restarts. An unchanged schedule is not rewritten.
/// A second replica creating a schedule at the same moment gets `ALREADY_EXISTS` and goes on
/// to the same check. Both schedules set the `Skip` overlap policy explicitly, so a run still
/// going when the next is due is not started twice.
///
/// # Errors
///
/// Returns an error if Temporal refuses to create, describe or update a schedule.
///
/// # Examples
///
/// ```no_run
/// use temporalio_client::Client;
/// use update_service::create_or_update_schedules;
///
/// # async fn example(client: &Client) -> anyhow::Result<()> {
/// create_or_update_schedules(client).await?;
/// # Ok(())
/// # }
/// ```
pub async fn create_or_update_schedules(client: &Client) -> anyhow::Result<()> {
    create_or_update_schedule(
        client,
        SWEEP_CATALOGUE_SCHEDULE_ID,
        UPDATE_SERVICE_TASK_QUEUE,
        || SweepCatalogueWorkflow::run,
        SweepCatalogueInput::default(),
        SWEEP_CATALOGUE_INTERVAL,
    )
    .await?;
    create_or_update_schedule(
        client,
        REQUESTED_MERGES_SCHEDULE_ID,
        UPDATE_SERVICE_TASK_QUEUE,
        || RequestedMergesWorkflow::run,
        (),
        REQUESTED_MERGES_INTERVAL,
    )
    .await?;
    create_or_update_schedule(
        client,
        TRACK_EPISODES_SCHEDULE_ID,
        EPISODE_TRACKING_TASK_QUEUE,
        || TrackEpisodesWorkflow::run,
        (),
        TRACK_EPISODES_INTERVAL,
    )
    .await
}

/// Creates the schedule `schedule_id` starting the workflow `build_workflow` returns on
/// `task_queue` with `input` every `interval`, or updates it.
///
/// An existing schedule is updated only when its action, spec or overlap policy differs; see
/// [`create_or_update_schedules`].
async fn create_or_update_schedule<W>(
    client: &Client,
    schedule_id: &str,
    task_queue: &str,
    build_workflow: impl Fn() -> W,
    input: W::Input,
    interval: Duration,
) -> anyhow::Result<()>
where
    W: HasWorkflowDefinition,
    W::Input: TemporalSerializable + Clone + Send + Sync + 'static,
{
    let options = CreateScheduleOptions::builder()
        .action(ScheduleAction::start_workflow(
            build_workflow(),
            input.clone(),
            task_queue,
            schedule_id,
        ))
        .spec(ScheduleSpec::from_interval(interval))
        .overlap_policy(ScheduleOverlapPolicy::Skip)
        .build();
    match client.create_schedule(schedule_id, options).await {
        Ok(_) => {
            event!(
                name: "update_service.schedule.created",
                Level::INFO,
                schedule.id = schedule_id,
                schedule.task_queue = task_queue,
                schedule.interval_seconds = interval.as_secs(),
                "created schedule {{schedule.id}} on {{schedule.task_queue}} every {{schedule.interval_seconds}} seconds",
            );
            Ok(())
        }
        Err(ScheduleError::Rpc(status)) if status.code() == Code::AlreadyExists => {
            update_schedule_when_changed(
                client,
                schedule_id,
                task_queue,
                build_workflow,
                input,
                interval,
            )
            .await
        }
        Err(other) => {
            Err(anyhow::Error::from(other)
                .context(format!("failed to create schedule {schedule_id}")))
        }
    }
}

/// Sets the existing schedule `schedule_id` to start the workflow `build_workflow` returns on
/// `task_queue` with `input` every `interval` with the `Skip` policy.
///
/// The update starts from the described schedule, so its pause and note stay, and it is sent
/// only when the action, the spec or the overlap policy differs. The action is replaced when its
/// workflow, task queue, workflow ID or stored input differs, since a workflow refuses an input
/// written by an older build.
async fn update_schedule_when_changed<W>(
    client: &Client,
    schedule_id: &str,
    task_queue: &str,
    build_workflow: impl Fn() -> W,
    input: W::Input,
    interval: Duration,
) -> anyhow::Result<()>
where
    W: HasWorkflowDefinition,
    W::Input: TemporalSerializable + Send + Sync + 'static,
{
    let handle = client.get_schedule_handle(schedule_id);
    let description = handle
        .describe(RpcOptions::default())
        .await
        .with_context(|| format!("failed to describe schedule {schedule_id}"))?;
    let is_action_current = is_schedule_action_current(
        client,
        &description.action(),
        schedule_id,
        task_queue,
        &build_workflow(),
        &input,
    )
    .await?;
    let stored_schedule = description.raw().schedule.clone();
    let mut update = description.into_update();
    update
        .set_spec(ScheduleSpec::from_interval(interval))
        .set_overlap_policy(ScheduleOverlapPolicy::Skip);
    if is_action_current && stored_schedule.as_ref() == Some(update.raw()) {
        return Ok(());
    }
    if !is_action_current {
        update.set_action(ScheduleAction::start_workflow(
            build_workflow(),
            input,
            task_queue,
            schedule_id,
        ));
    }
    handle
        .send_update(update, RpcOptions::default())
        .await
        .with_context(|| format!("failed to update schedule {schedule_id}"))?;
    event!(
        name: "update_service.schedule.updated",
        Level::INFO,
        schedule.id = schedule_id,
        schedule.task_queue = task_queue,
        schedule.interval_seconds = interval.as_secs(),
        "updated schedule {{schedule.id}} on {{schedule.task_queue}} to every {{schedule.interval_seconds}} seconds",
    );
    Ok(())
}

/// Returns whether a schedule's stored `action` starts `workflow` on `task_queue` with `input`
/// as `schedule_id`.
///
/// Compares the stored input payloads with `input` encoded by the client's data converter, as
/// the schedule stored it. An input that encodes to no payloads, such as `()`, is stored as none.
///
/// # Errors
///
/// Returns an error if `input` cannot be encoded.
async fn is_schedule_action_current<W>(
    client: &Client,
    action: &ScheduleDescriptionAction,
    schedule_id: &str,
    task_queue: &str,
    workflow: &W,
    input: &W::Input,
) -> anyhow::Result<bool>
where
    W: HasWorkflowDefinition,
    W::Input: TemporalSerializable + 'static,
{
    let ScheduleDescriptionAction::StartWorkflow(start_action) = action else {
        return Ok(false);
    };
    let expected_payloads = client
        .data_converter()
        .to_payloads(
            &SerializationContextData::Workflow(WorkflowSerializationContext::new()),
            input,
        )
        .await
        .with_context(|| format!("failed to encode the input of schedule {schedule_id}"))?;
    Ok(start_action.workflow_type() == workflow.name()
        && start_action.task_queue() == task_queue
        && start_action.workflow_id() == schedule_id
        && start_action.raw_args().unwrap_or_default() == expected_payloads.as_slice())
}

/// Parses `BUDGETED_PROVIDERS`, a comma-separated list of provider names.
///
/// Unset keeps [`DEFAULT_BUDGETED_PROVIDERS`]; a set but blank value budgets no provider, so
/// refreshes fetch every provider's pages.
fn parse_budgeted_providers(raw_value: Option<String>) -> anyhow::Result<BTreeSet<Provider>> {
    let Some(provider_list) = raw_value else {
        return Ok(DEFAULT_BUDGETED_PROVIDERS.into_iter().collect());
    };
    provider_list
        .split(',')
        .map(str::trim)
        .filter(|provider_name| !provider_name.is_empty())
        .map(|provider_name| {
            Provider::from_str(provider_name).map_err(|parse_error| {
                anyhow!(
                    "invalid BUDGETED_PROVIDERS: {provider_name:?} is not a provider: {parse_error}"
                )
            })
        })
        .collect()
}

/// Loads `SWEEP_PAGE_SIZE`, `ON_DEMAND_REFRESH_AGE_YEARS` and `MAX_PENDING_BULK_REFRESHES`.
fn load_bulk_refresh_settings(
    lookup: &impl Fn(&str) -> Option<String>,
) -> anyhow::Result<BulkRefreshSettings> {
    let page_size = parse_int(
        "SWEEP_PAGE_SIZE",
        find_non_blank(lookup, "SWEEP_PAGE_SIZE"),
        DEFAULT_SWEEP_PAGE_SIZE,
    )?;
    let on_demand_refresh_age_years = parse_int(
        "ON_DEMAND_REFRESH_AGE_YEARS",
        find_non_blank(lookup, "ON_DEMAND_REFRESH_AGE_YEARS"),
        DEFAULT_ON_DEMAND_REFRESH_AGE_YEARS,
    )?;
    let max_pending_bulk_refreshes = parse_int(
        "MAX_PENDING_BULK_REFRESHES",
        find_non_blank(lookup, "MAX_PENDING_BULK_REFRESHES"),
        DEFAULT_MAX_PENDING_BULK_REFRESHES,
    )?;
    BulkRefreshSettings::new()
        .try_with_page_size(page_size)
        .and_then(|settings| {
            settings.try_with_on_demand_refresh_age_years(on_demand_refresh_age_years)
        })
        .and_then(|settings| {
            settings.try_with_max_pending_bulk_refreshes(max_pending_bulk_refreshes)
        })
        .map_err(|settings_error| anyhow!("invalid sweep settings: {settings_error}"))
}

/// Loads the five episode tracking settings and validates their bounds.
fn load_episode_tracking_settings(
    lookup: &impl Fn(&str) -> Option<String>,
) -> anyhow::Result<EpisodeTrackingSettings> {
    let window_days = parse_int(
        "EPISODE_TRACKING_WINDOW_DAYS",
        find_non_blank(lookup, "EPISODE_TRACKING_WINDOW_DAYS"),
        DEFAULT_EPISODE_TRACKING_WINDOW_DAYS,
    )?;
    let retry_days = parse_int(
        "EPISODE_RETRY_DAYS",
        find_non_blank(lookup, "EPISODE_RETRY_DAYS"),
        DEFAULT_EPISODE_RETRY_DAYS,
    )?;
    let follow_up_days = parse_follow_up_days(lookup("EPISODE_FOLLOW_UP_DAYS"))?;
    let daily_retries = parse_int(
        "EPISODE_DAILY_RETRIES",
        find_non_blank(lookup, "EPISODE_DAILY_RETRIES"),
        DEFAULT_EPISODE_DAILY_RETRIES,
    )?;
    let retry_wait_hours = parse_int(
        "EPISODE_RETRY_WAIT_HOURS",
        find_non_blank(lookup, "EPISODE_RETRY_WAIT_HOURS"),
        DEFAULT_EPISODE_RETRY_WAIT_HOURS,
    )?;
    EpisodeTrackingSettings::new()
        .try_with_window_days(window_days)
        .and_then(|settings| settings.try_with_retry_days(retry_days))
        .and_then(|settings| settings.try_with_follow_up_days(follow_up_days))
        .map(|settings| settings.with_daily_retries(daily_retries))
        .and_then(|settings| settings.try_with_retry_wait_hours(retry_wait_hours))
        .map_err(|settings_error| anyhow!("invalid episode tracking settings: {settings_error}"))
}

/// Parses `EPISODE_FOLLOW_UP_DAYS`, a comma-separated list of whole days.
///
/// Unset keeps [`DEFAULT_EPISODE_FOLLOW_UP_DAYS`]; set to blank disables follow-ups (`vec![]`).
fn parse_follow_up_days(raw_value: Option<String>) -> anyhow::Result<Vec<u32>> {
    let Some(days_text) = raw_value else {
        return Ok(DEFAULT_EPISODE_FOLLOW_UP_DAYS.to_vec());
    };
    let trimmed = days_text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    trimmed
        .split(',')
        .map(|raw_entry| {
            let entry_text = raw_entry.trim();
            entry_text.parse::<u32>().with_context(|| {
                format!(
                    "invalid EPISODE_FOLLOW_UP_DAYS: {entry_text:?} in {days_text:?} must be a positive whole day integer"
                )
            })
        })
        .collect()
}

fn find_non_blank(lookup: impl Fn(&str) -> Option<String>, key: &str) -> Option<String> {
    lookup(key)
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn parse_optional_grpc_endpoint_url(
    lookup: &impl Fn(&str) -> Option<String>,
    setting_name: &str,
    default_url: &Url,
) -> anyhow::Result<Url> {
    match find_non_blank(lookup, setting_name) {
        Some(raw_endpoint) => parse_grpc_endpoint_url(setting_name, &raw_endpoint),
        None => Ok(default_url.clone()),
    }
}

fn parse_grpc_endpoint_url(name: &str, raw_value: &str) -> anyhow::Result<Url> {
    let trimmed = raw_value.trim();
    let candidate = if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("http://{trimmed}")
    };
    let parsed = Url::parse(&candidate)
        .with_context(|| format!("invalid {name}: {raw_value:?} is not a valid URL"))?;
    ensure!(
        matches!(parsed.scheme(), "http" | "https") && parsed.has_host() && parsed.path() == "/",
        "invalid {name}: must be host:port or an http(s) URL without a path, got {raw_value:?}"
    );
    Ok(parsed)
}

/// Parses `SEED_STORE_URL`, refusing a URL that names no store `object_store` knows.
fn parse_seed_store_url(raw_value: &str) -> anyhow::Result<Url> {
    let seed_store_url = Url::parse(raw_value.trim()).with_context(|| {
        format!("invalid SEED_STORE_URL: {raw_value:?} is not a URL, such as file:///app/data/seed_cleaning")
    })?;
    object_store::ObjectStoreScheme::parse(&seed_store_url).with_context(|| {
        format!(
            "invalid SEED_STORE_URL: {raw_value:?} names no store object_store knows; use a \
             file:// folder or an s3:// bucket"
        )
    })?;
    Ok(seed_store_url)
}

/// Parses the integer setting `name`, or returns `default_value` when it is unset.
///
/// Settings whose range a typed builder checks use this directly, so each bound is checked
/// in one place.
fn parse_int<T>(name: &str, raw_value: Option<String>, default_value: T) -> anyhow::Result<T>
where
    T: std::str::FromStr,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    raw_value.map_or(Ok(default_value), |value| {
        value
            .parse::<T>()
            .with_context(|| format!("invalid {name}: {value:?} must be an integer"))
    })
}

fn parse_min_int<T>(
    name: &str,
    raw_value: Option<String>,
    default_value: T,
    min_value: T,
) -> anyhow::Result<T>
where
    T: std::str::FromStr + PartialOrd + Copy + fmt::Display,
    T::Err: std::error::Error + Send + Sync + 'static,
{
    let parsed = parse_int(name, raw_value, default_value)?;
    ensure!(
        parsed >= min_value,
        "invalid {name}: must be at least {min_value}"
    );
    Ok(parsed)
}

fn parse_positive_budget(
    setting_name: &str,
    raw_budget: Option<String>,
    default_budget: NonZeroU32,
) -> anyhow::Result<NonZeroU32> {
    let Some(budget_text) = raw_budget else {
        return Ok(default_budget);
    };
    budget_text.parse::<NonZeroU32>().with_context(|| {
        format!("invalid {setting_name}: {budget_text:?} must be a positive integer (>= 1)")
    })
}

fn load_worker_versioning(
    lookup: &impl Fn(&str) -> Option<String>,
) -> anyhow::Result<(WorkerDeploymentVersion, Option<VersioningBehavior>)> {
    let raw_build_id = find_non_blank(lookup, "WORKER_BUILD_ID");
    let raw_behavior = find_non_blank(lookup, "WORKER_VERSIONING_BEHAVIOR");
    let (build_id, versioning_behavior) = match (raw_build_id, raw_behavior) {
        (None, None) => (env!("CARGO_PKG_VERSION").to_owned(), None),
        (Some(build_id), Some(behavior_text)) => {
            (build_id, Some(parse_versioning_behavior(&behavior_text)?))
        }
        (Some(build_id), None) => bail!(
            "WORKER_VERSIONING_BEHAVIOR must be set when WORKER_BUILD_ID ({build_id:?}) is set \
             (expected pinned or auto_upgrade)"
        ),
        (None, Some(behavior_text)) => {
            // Validate the behavior value first so a typo is reported clearly alongside the missing build ID.
            let _ = parse_versioning_behavior(&behavior_text)?;
            bail!(
                "WORKER_BUILD_ID must be set when WORKER_VERSIONING_BEHAVIOR ({behavior_text:?}) is set"
            );
        }
    };
    let deployment_name = find_non_blank(lookup, "WORKER_DEPLOYMENT_NAME")
        .unwrap_or_else(|| UPDATE_SERVICE_TASK_QUEUE.to_owned());
    let deployment_version = WorkerDeploymentVersion::builder()
        .deployment_name(deployment_name)
        .build_id(build_id)
        .build();
    Ok((deployment_version, versioning_behavior))
}

fn parse_versioning_behavior(raw_value: &str) -> anyhow::Result<VersioningBehavior> {
    match raw_value.to_ascii_lowercase().as_str() {
        "pinned" => Ok(VersioningBehavior::Pinned),
        "auto_upgrade" | "auto-upgrade" => Ok(VersioningBehavior::AutoUpgrade),
        _ => bail!(
            "invalid WORKER_VERSIONING_BEHAVIOR: {raw_value:?} (expected pinned or auto_upgrade)"
        ),
    }
}

// Compile-time checks ensuring public types stay Send + Sync and public async futures stay Send.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    fn assert_future_send<F: Future + Send>(_: F) {}
    fn assert_public_futures_send(
        settings: &QueueConfigSettings,
        client: &Client,
        budget: NonZeroU32,
    ) {
        assert_future_send(configure_provider_queues(settings));
        assert_future_send(configure_provider_queues_with_client(
            client, "echora", budget,
        ));
    }

    assert_send_sync::<QueueConfigSettings>();
    assert_send_sync::<UpdateServiceSettings>();
    assert_send_sync::<ConfiguredProviderQueue>();
    let _: fn(&QueueConfigSettings, &Client, NonZeroU32) = assert_public_futures_send;
};

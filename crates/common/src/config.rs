//! Environment-backed settings shared across Echora Rust services.

use std::collections::HashMap;
use std::env;
use std::fmt;
use std::net::{IpAddr, SocketAddr};
use std::ops::RangeInclusive;
use std::path::Path;
use std::str::FromStr;

use crate::Error;

/// Default gRPC port for the PostgreSQL Service.
///
/// Chosen right after `8001` (`vector_service`), `8002` (`enrichment_service`),
/// and `8003` (`review_page`) to avoid port collisions in local compose.
const DEFAULT_POSTGRES_SERVICE_PORT: u16 = 8004;

/// Default NATS server URL, the client port of the dev compose `nats` service.
///
/// `4222` is the port NATS clients use by convention. Compose and production
/// set `NATS_URL` to the server's own host name.
const DEFAULT_NATS_URL: &str = "nats://localhost:4222";

/// Copies JetStream keeps of each event stream unless `NATS_STREAM_REPLICAS` says otherwise.
///
/// One copy is all a single server, such as the dev compose NATS, accepts.
const DEFAULT_NATS_STREAM_REPLICAS: usize = 1;

/// Replica counts JetStream accepts for a stream.
///
/// The NATS stream API refuses fewer than one copy and more than five, and production
/// clusters of three servers use three.
const NATS_STREAM_REPLICAS_RANGE: RangeInclusive<usize> = 1..=5;

/// Every port a server may listen on; port 0 would ask the system for any free port.
const PORT_RANGE: RangeInclusive<u16> = 1..=u16::MAX;

/// Holds deployment environment, logging, and telemetry configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommonSettings {
    /// Deployment environment name (for example `development` or `production`).
    pub environment: String,
    /// Whether debug behavior is enabled.
    pub debug: bool,
    /// Minimum log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`).
    pub log_level: String,
    /// OpenTelemetry configuration matching Python `ObservabilityConfig`.
    pub observability: ObservabilitySettings,
    /// Network bind address for the PostgreSQL Service gRPC server.
    pub postgres_service_host: String,
    /// Network bind port for the PostgreSQL Service gRPC server.
    pub postgres_service_port: u16,
    /// URL of the NATS server that carries catalogue and notification events.
    ///
    /// The NATS client checks it when it connects.
    pub nats_url: String,
    /// Copies JetStream keeps of each event stream, 1 to 5.
    ///
    /// Every stream setup applies it, so a count changed by hand on the server is put back.
    pub nats_stream_replicas: usize,
}

/// Holds OpenTelemetry toggle and exporter configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Mirrors Python ObservabilityConfig env toggles"
)]
pub struct ObservabilitySettings {
    /// Enables OpenTelemetry initialization.
    pub otel_enabled: bool,
    /// OTLP gRPC collector endpoint URL.
    pub otel_exporter_otlp_endpoint: String,
    /// Enables structured logging setup.
    pub otel_enable_logging: bool,
    /// Enables distributed tracing setup.
    pub otel_enable_tracing: bool,
    /// Enables metrics export setup.
    pub otel_enable_metrics: bool,
}

impl Default for ObservabilitySettings {
    fn default() -> Self {
        Self {
            otel_enabled: true,
            otel_exporter_otlp_endpoint: "http://localhost:4317".to_owned(),
            otel_enable_logging: true,
            otel_enable_tracing: true,
            otel_enable_metrics: true,
        }
    }
}

impl Default for CommonSettings {
    fn default() -> Self {
        Self {
            environment: "development".to_owned(),
            debug: true,
            log_level: "INFO".to_owned(),
            observability: ObservabilitySettings::default(),
            postgres_service_host: "0.0.0.0".to_owned(),
            postgres_service_port: DEFAULT_POSTGRES_SERVICE_PORT,
            nats_url: DEFAULT_NATS_URL.to_owned(),
            nats_stream_replicas: DEFAULT_NATS_STREAM_REPLICAS,
        }
    }
}

impl CommonSettings {
    /// Loads settings from process environment, `.env`, and built-in defaults.
    ///
    /// Process environment variables take precedence over `.env` entries, matching
    /// Python's `EnvSettings`.
    ///
    /// # Errors
    ///
    /// Returns an error when an environment variable cannot be parsed as a valid
    /// boolean, port, or log level, or when `.env` exists but cannot be read.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use common::CommonSettings;
    ///
    /// // With none of the variables set in the environment or in `.env`:
    /// let settings = CommonSettings::from_env()?;
    /// assert_eq!(settings.log_level, "INFO");
    /// assert_eq!(settings.postgres_service_addr()?.to_string(), "0.0.0.0:8004");
    /// # Ok::<(), common::Error>(())
    /// ```
    pub fn from_env() -> Result<Self, Error> {
        Self::from_sources(|name| env::var(name).ok(), Path::new(".env"))
    }

    /// Loads settings from `read_environment`, then the `.env` file at `dotenv_path`, then defaults.
    ///
    /// A value `read_environment` returns wins over the same name in the file. A missing
    /// file is allowed, so a deployment can rely on its environment alone.
    ///
    /// # Errors
    ///
    /// Returns an error when the file exists but cannot be read or parsed, or when a
    /// value fails validation.
    pub(crate) fn from_sources(
        read_environment: impl Fn(&str) -> Option<String>,
        dotenv_path: &Path,
    ) -> Result<Self, Error> {
        let dotenv_values = load_optional_dotenv(dotenv_path)?;
        Self::from_lookup(|name| {
            read_environment(name).or_else(|| dotenv_values.get(name).cloned())
        })
    }

    /// Loads settings from a custom lookup function without reading process state.
    ///
    /// # Errors
    ///
    /// Returns an error when any looked-up value fails validation.
    ///
    /// # Examples
    ///
    /// ```
    /// use common::CommonSettings;
    ///
    /// let settings = CommonSettings::from_lookup(|name| match name {
    ///     "LOG_LEVEL" => Some("debug".to_owned()),
    ///     "POSTGRES_SERVICE_PORT" => Some("9004".to_owned()),
    ///     _ => None,
    /// })?;
    /// assert_eq!(settings.log_level, "DEBUG");
    /// assert_eq!(settings.postgres_service_port, 9004);
    /// # Ok::<(), common::Error>(())
    /// ```
    pub fn from_lookup<F>(lookup: F) -> Result<Self, Error>
    where
        F: Fn(&str) -> Option<String>,
    {
        let defaults = Self::default();
        let environment = lookup("ENVIRONMENT").unwrap_or(defaults.environment);
        let debug = parse_bool(&lookup, "DEBUG", defaults.debug)?;
        let log_level = parse_log_level(&lookup, "LOG_LEVEL", &defaults.log_level)?;
        let postgres_service_host =
            lookup("POSTGRES_SERVICE_HOST").unwrap_or(defaults.postgres_service_host);
        let postgres_service_port = parse_port(
            &lookup,
            "POSTGRES_SERVICE_PORT",
            defaults.postgres_service_port,
        )?;
        let nats_url = parse_non_blank(&lookup, "NATS_URL", defaults.nats_url)?;
        let nats_stream_replicas = parse_in_range(
            &lookup,
            "NATS_STREAM_REPLICAS",
            defaults.nats_stream_replicas,
            NATS_STREAM_REPLICAS_RANGE,
        )?;

        let obs_defaults = defaults.observability;
        let observability = ObservabilitySettings {
            otel_enabled: parse_bool(&lookup, "OTEL_ENABLED", obs_defaults.otel_enabled)?,
            otel_exporter_otlp_endpoint: lookup("OTEL_EXPORTER_OTLP_ENDPOINT")
                .unwrap_or(obs_defaults.otel_exporter_otlp_endpoint),
            otel_enable_logging: parse_bool(
                &lookup,
                "OTEL_ENABLE_LOGGING",
                obs_defaults.otel_enable_logging,
            )?,
            otel_enable_tracing: parse_bool(
                &lookup,
                "OTEL_ENABLE_TRACING",
                obs_defaults.otel_enable_tracing,
            )?,
            otel_enable_metrics: parse_bool(
                &lookup,
                "OTEL_ENABLE_METRICS",
                obs_defaults.otel_enable_metrics,
            )?,
        };

        Ok(Self {
            environment,
            debug,
            log_level,
            observability,
            postgres_service_host,
            postgres_service_port,
            nats_url,
            nats_stream_replicas,
        })
    }

    /// Parses the PostgreSQL Service listen address into a `SocketAddr`.
    ///
    /// # Errors
    ///
    /// Returns an error when `postgres_service_host` and `postgres_service_port`
    /// do not form a valid socket address.
    ///
    /// # Examples
    ///
    /// ```
    /// use common::CommonSettings;
    ///
    /// let settings = CommonSettings {
    ///     postgres_service_host: "[::1]".to_owned(),
    ///     ..CommonSettings::default()
    /// };
    /// assert_eq!(settings.postgres_service_addr()?.to_string(), "[::1]:8004");
    /// # Ok::<(), common::Error>(())
    /// ```
    pub fn postgres_service_addr(&self) -> Result<SocketAddr, Error> {
        let host = self.postgres_service_host.as_str();
        let ip_text = match (host.strip_prefix('['), host.strip_suffix(']')) {
            (Some(stripped), Some(_)) => &stripped[..stripped.len() - 1],
            (None, None) => host,
            _ => {
                return Err(Error::invalid_env(
                    "POSTGRES_SERVICE_HOST",
                    "unbalanced brackets in IP address",
                ));
            }
        };
        let ip = ip_text
            .parse::<IpAddr>()
            .map_err(|err| Error::invalid_env("POSTGRES_SERVICE_HOST", err.to_string()))?;
        Ok(SocketAddr::new(ip, self.postgres_service_port))
    }
}

fn load_optional_dotenv(path: &Path) -> Result<HashMap<String, String>, Error> {
    match dotenvy::from_path_iter(path) {
        Ok(iter) => {
            let mut values = HashMap::new();
            for env_entry in iter {
                let (key, value) = env_entry?;
                values.insert(key, value);
            }
            Ok(values)
        }
        Err(err) if err.not_found() => Ok(HashMap::new()),
        Err(err) => Err(Error::from(err)),
    }
}

fn parse_bool<F>(lookup: &F, name: &'static str, default: bool) -> Result<bool, Error>
where
    F: Fn(&str) -> Option<String>,
{
    let Some(env_value) = lookup(name) else {
        return Ok(default);
    };
    match env_value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        _ => Err(Error::invalid_env(
            name,
            format!("expected boolean, got {env_value:?}"),
        )),
    }
}

fn parse_port<F>(lookup: &F, name: &'static str, default: u16) -> Result<u16, Error>
where
    F: Fn(&str) -> Option<String>,
{
    parse_in_range(lookup, name, default, PORT_RANGE)
}

/// Reads a number setting that must fall within `allowed`, or `default` when it is unset.
fn parse_in_range<F, T>(
    lookup: &F,
    name: &'static str,
    default: T,
    allowed: RangeInclusive<T>,
) -> Result<T, Error>
where
    F: Fn(&str) -> Option<String>,
    T: FromStr + PartialOrd + fmt::Display,
    T::Err: fmt::Display,
{
    let Some(env_value) = lookup(name) else {
        return Ok(default);
    };
    let number: T = env_value
        .trim()
        .parse()
        .map_err(|err| Error::invalid_env(name, format!("invalid number {env_value:?}: {err}")))?;
    if allowed.contains(&number) {
        Ok(number)
    } else {
        Err(Error::invalid_env(
            name,
            format!(
                "must be between {} and {}, got {number}",
                allowed.start(),
                allowed.end()
            ),
        ))
    }
}

/// Reads a text setting that must not be blank, or `default` when it is unset.
///
/// A blank value is refused rather than read as unset, since it is most likely a template
/// line nobody filled in.
fn parse_non_blank<F>(lookup: &F, name: &'static str, default: String) -> Result<String, Error>
where
    F: Fn(&str) -> Option<String>,
{
    match lookup(name) {
        None => Ok(default),
        Some(env_value) if env_value.trim().is_empty() => {
            Err(Error::invalid_env(name, "must not be blank"))
        }
        Some(env_value) => Ok(env_value.trim().to_owned()),
    }
}

fn parse_log_level<F>(lookup: &F, name: &'static str, default: &str) -> Result<String, Error>
where
    F: Fn(&str) -> Option<String>,
{
    let Some(env_value) = lookup(name) else {
        return Ok(default.to_owned());
    };
    let normalized_level = env_value.trim().to_ascii_uppercase();
    match normalized_level.as_str() {
        "DEBUG" | "INFO" | "WARNING" | "ERROR" | "CRITICAL" => Ok(normalized_level),
        _ => Err(Error::invalid_env(
            name,
            format!("expected DEBUG, INFO, WARNING, ERROR, or CRITICAL, got {env_value:?}"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_lookup_uses_defaults_when_unset() {
        let settings = CommonSettings::from_lookup(|_| None).expect("defaults should be valid");
        assert_eq!(settings.environment, "development");
        assert!(settings.debug);
        assert_eq!(settings.log_level, "INFO");
        assert_eq!(settings.postgres_service_host, "0.0.0.0");
        assert_eq!(settings.postgres_service_port, 8004);
        assert_eq!(settings.nats_url, "nats://localhost:4222");
        assert_eq!(settings.nats_stream_replicas, 1);
        assert!(settings.observability.otel_enabled);
        assert_eq!(
            settings.observability.otel_exporter_otlp_endpoint,
            "http://localhost:4317"
        );
    }

    #[test]
    fn from_lookup_parses_overrides_and_socket_addr() {
        let overrides = HashMap::from([
            ("ENVIRONMENT", "production"),
            ("DEBUG", "false"),
            ("LOG_LEVEL", "warning"),
            ("POSTGRES_SERVICE_HOST", "127.0.0.1"),
            ("POSTGRES_SERVICE_PORT", "9004"),
            ("OTEL_ENABLED", "0"),
            ("NATS_URL", " nats://nats:4222 "),
            ("NATS_STREAM_REPLICAS", "3"),
        ]);
        let settings = CommonSettings::from_lookup(|name| {
            overrides.get(name).map(|value| (*value).to_owned())
        })
        .expect("overrides should parse");

        assert_eq!(settings.environment, "production");
        assert_eq!(settings.nats_url, "nats://nats:4222");
        assert_eq!(settings.nats_stream_replicas, 3);
        assert!(!settings.debug);
        assert_eq!(settings.log_level, "WARNING");
        assert!(!settings.observability.otel_enabled);
        assert_eq!(
            settings
                .postgres_service_addr()
                .expect("valid socket address")
                .to_string(),
            "127.0.0.1:9004"
        );
    }

    #[test]
    fn from_lookup_invalid_values_return_invalid_env_naming_setting() {
        let bad_port = CommonSettings::from_lookup(|name| {
            (name == "POSTGRES_SERVICE_PORT").then(|| "0".to_owned())
        })
        .expect_err("port 0 must fail");
        assert!(bad_port.is_invalid_env());

        let bad_bool = CommonSettings::from_lookup(|name| {
            (name == "OTEL_ENABLED").then(|| "maybe".to_owned())
        })
        .expect_err("non-boolean must fail");
        assert!(bad_bool.is_invalid_env());

        let unparseable_port = CommonSettings::from_lookup(|name| {
            (name == "POSTGRES_SERVICE_PORT").then(|| "70000".to_owned())
        })
        .expect_err("a port above 65535 must fail");
        assert!(unparseable_port.is_invalid_env());

        let unknown_level =
            CommonSettings::from_lookup(|name| (name == "LOG_LEVEL").then(|| "VERBOSE".to_owned()))
                .expect_err("an unknown log level must fail");
        assert!(unknown_level.is_invalid_env());

        for blank_url in ["", "   "] {
            let blank_nats_url = CommonSettings::from_lookup(|name| {
                (name == "NATS_URL").then(|| blank_url.to_owned())
            })
            .expect_err("a blank NATS_URL must fail");
            assert!(blank_nats_url.is_invalid_env());
            assert!(
                blank_nats_url
                    .to_string()
                    .starts_with("invalid environment variable NATS_URL: must not be blank")
            );
        }

        for (replicas, reason) in [
            ("0", "must be between 1 and 5, got 0"),
            ("6", "must be between 1 and 5, got 6"),
            ("-1", "invalid number \"-1\""),
            ("three", "invalid number \"three\""),
        ] {
            let bad_replicas = CommonSettings::from_lookup(|name| {
                (name == "NATS_STREAM_REPLICAS").then(|| replicas.to_owned())
            })
            .expect_err(replicas);
            assert!(bad_replicas.is_invalid_env());
            assert!(
                bad_replicas
                    .to_string()
                    .contains(&format!("NATS_STREAM_REPLICAS: {reason}")),
                "{bad_replicas}"
            );
        }
    }

    fn write_dotenv_file(file_name: &str, contents: &str) -> std::path::PathBuf {
        let dotenv_path =
            std::env::temp_dir().join(format!("echora-common-{}-{file_name}", std::process::id()));
        std::fs::write(&dotenv_path, contents).expect("write the .env file");
        dotenv_path
    }

    #[test]
    fn from_sources_environment_overrides_dotenv_file_and_defaults() {
        let dotenv_path = write_dotenv_file("layered.env", "DEBUG=false\nLOG_LEVEL=debug\n");

        let settings = CommonSettings::from_sources(
            |name| (name == "LOG_LEVEL").then(|| "ERROR".to_owned()),
            &dotenv_path,
        )
        .expect("layered settings load");

        assert!(!settings.debug);
        assert_eq!(settings.log_level, "ERROR");
        assert_eq!(settings.environment, "development");
    }

    #[test]
    fn from_sources_missing_dotenv_file_uses_environment_and_defaults() {
        let missing_path = std::env::temp_dir().join("echora-common-no-such-file.env");

        let settings = CommonSettings::from_sources(
            |name| (name == "ENVIRONMENT").then(|| "production".to_owned()),
            &missing_path,
        )
        .expect("a missing .env file is allowed");

        assert_eq!(settings.environment, "production");
        assert!(settings.debug);
    }

    #[test]
    fn from_sources_unreadable_dotenv_file_returns_dotenv_error() {
        let malformed_path = write_dotenv_file("malformed.env", "DEBUG='unterminated\n");
        let directory_path = std::env::temp_dir();

        let malformed_error = CommonSettings::from_sources(|_| None, &malformed_path)
            .expect_err("a malformed .env file must be refused");
        let directory_error = CommonSettings::from_sources(|_| None, &directory_path)
            .expect_err("a directory is not a .env file");
        let file_parent_error =
            CommonSettings::from_sources(|_| None, &malformed_path.join("child.env"))
                .expect_err("a path under a file cannot be opened");

        assert!(malformed_error.is_dotenv());
        assert!(directory_error.is_dotenv());
        assert!(file_parent_error.is_dotenv());
    }

    #[test]
    fn postgres_service_addr_supports_ipv6_bare_and_bracketed() {
        for (host, expected) in [("::1", "[::1]:8004"), ("[::1]", "[::1]:8004")] {
            let settings = CommonSettings::from_lookup(|name| {
                (name == "POSTGRES_SERVICE_HOST").then(|| host.to_owned())
            })
            .expect("valid host");
            assert_eq!(
                settings
                    .postgres_service_addr()
                    .expect("valid ipv6 socket address")
                    .to_string(),
                expected
            );
        }

        let unbalanced = CommonSettings::from_lookup(|name| {
            (name == "POSTGRES_SERVICE_HOST").then(|| "[::1".to_owned())
        })
        .expect("settings parse");
        assert!(
            unbalanced
                .postgres_service_addr()
                .expect_err("unbalanced brackets must fail")
                .is_invalid_env()
        );
    }
}

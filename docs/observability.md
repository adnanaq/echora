# Echora Observability Guide

This document provides a comprehensive overview of the observability stack, Service Level Objectives (SLOs), and telemetry specifications for the Echora platform.

---

## 1. Local Runbook

### Start Stack

```bash
# Start observability backend (Prometheus, Loki, Tempo, Grafana, OTel Collector)
docker compose -f docker/docker-compose.obs.yml up -d

# Start services with observability enabled
docker compose -f docker/docker-compose.dev.yml -f docker/docker-compose.obs.yml up -d
```

### Endpoints

- **Grafana**: `http://localhost:3000` (Default: `admin` / `admin`)
- **Prometheus**: `http://localhost:9090`
- **Alertmanager**: `http://localhost:9093`
- **Loki**: `http://localhost:3100`
- **Tempo**: `http://localhost:3200`
- **OTLP gRPC Ingest**: `http://localhost:4317`
- **OTLP HTTP Ingest**: `http://localhost:4318`

### Smoke Checks

```bash
# Collector metrics
curl -sf http://localhost:8889/metrics | head

# Prometheus targets
curl -sf http://localhost:9090/api/v1/targets | jq '.status'

# Backend readiness
curl -sf http://localhost:9093/-/ready  # Alertmanager
curl -sf http://localhost:3100/ready    # Loki
curl -sf http://localhost:3200/ready    # Tempo

# Emit a test trace and metric for end-to-end verification
uv run scripts/observability_smoke_check.py --endpoint http://localhost:4317

# Check the alert rules, then run their unit tests (both run in the Observability Smoke workflow)
docker compose -f docker/docker-compose.obs.yml run --rm --no-deps \
  --entrypoint promtool prometheus check rules /etc/prometheus/alert-rules.yml
docker compose -f docker/docker-compose.obs.yml run --rm --no-deps \
  -v "$PWD/docker/observability/prometheus-alert-rules.test.yaml:/etc/prometheus/alert-rules.test.yml:ro" \
  --entrypoint promtool prometheus test rules /etc/prometheus/alert-rules.test.yml
```

The alert rule tests in `docker/observability/prometheus-alert-rules.test.yaml` feed made-up metric values to the rules and state which alerts must fire. A new or changed rule gets a test there.

---

## 2. Platform Architecture

The observability stack follows a multi-tier architecture to ensure reliability and scalability:

1.  **Instrumented Services**: Use `libs/observability` to emit logs, traces, and metrics via OTLP gRPC.
2.  **OTel Collector (Agent)**: Runs alongside services (or as a local sidecar) to perform initial batching and resource detection.
3.  **OTel Collector (Gateway)**: A centralized tier that handles **Tail Sampling** (30s decision wait) and PII redaction before exporting to backends.
4.  **Backends**: Prometheus (Metrics), Tempo (Traces), Loki (Logs).
5.  **Visualization**: Grafana dashboards with deep cross-signal correlation.

---

## 3. Service Level Objectives (SLOs)

These objectives define the target performance and reliability for the Echora platform.

### Availability SLO
- **Objective**: 99.9% monthly availability.
- **Indicator**: Ratio of successful RPCs to total RPCs.
- **Metric**: `echora_rpc_requests_total` and `echora_rpc_errors_total`.
- **Target**: `(sum(rate(echora_rpc_errors_total[30d])) / sum(rate(echora_rpc_requests_total[30d]))) < 0.001`.

### Latency SLO
- **Objective**: P99 latency < 500ms for Search; P99 < 2s for all other RPCs.
- **Indicator**: Histogram quantile of RPC durations.
- **Metric**: `echora_rpc_duration_seconds_bucket`.
- **Target**: `histogram_quantile(0.99, rate(echora_rpc_duration_seconds_bucket[5m])) < 0.5`.

### Error SLO
- **Objective**: Overall gRPC error ratio < 1% over rolling 5-minute windows.
- **Indicator**: Non-OK response rate (including business-logic failures).
- **Metric**: `echora_rpc_errors_total`.

### Burn-Rate Policy
- **Fast Burn (Page)**: 14.4x burn over 1h window (exhausts budget in < 2 days).
- **Slow Burn (Ticket)**: 6x burn over 6h window (exhausts budget in < 5 days).

---

## 4. Telemetry Specification

### 4.1 Trace Architecture

Echora uses **W3C Trace Context** (traceparent headers) to propagate identity across service boundaries.

```mermaid
sequenceDiagram
    participant U as User/Client
    participant V as Vector Service
    participant Q as Qdrant DB
    participant E as Enrichment Service

    U->>V: SearchRequest (gRPC)
    Note over V: AioServerInterceptor starts span
    V->>Q: query_points / query_batch_points
    Note over Q: qdrant.<call> span nested under Search
    Q-->>V: results
    V-->>U: SearchResponse
```

### 4.2 Metrics Registry

The following metrics are tracked across the platform. Every metric also carries a
`deployment_environment` label, which the collector copies from the service's
`deployment.environment`, so one stack can tell development and production apart.

| Metric Name | Type | Description |
|-------------|------|-------------|
| `echora_rpc_requests_total` | Counter | Total RPC requests handled by the service. |
| `echora_rpc_errors_total` | Counter | Total RPC requests that ended in transport or business error. |
| `echora_rpc_duration_seconds` | Histogram | RPC handler duration in seconds. |
| `echora_inflight_rpcs` | UpDownCounter | Number of RPC calls currently being processed. |
| `echora_db_query_duration_seconds` | Histogram | Qdrant database query duration in seconds. |
| `echora_db_errors_total` | Counter | Total database errors. |
| `echora_embedding_duration_seconds` | Histogram | Embedding model inference duration in seconds. |
| `echora_embedding_cache_total` | Counter | Embedding cache lookups by result (hit/miss) and modality. |
| `echora_search_results_count` | Histogram | Number of results returned per search request. |
| `echora_search_empty_results_total` | Counter | Total search requests that returned zero results. |
| `echora_pipeline_runs_total` | Counter | Total enrichment pipeline executions. |
| `echora_pipeline_duration_seconds` | Histogram | Enrichment pipeline execution duration. |
| `echora_enrichment_api_requests_total` | Counter | External anime API fetches by provider and status. |
| `echora_enrichment_api_duration_seconds` | Histogram | External anime API fetch duration by provider. |
| `echora_image_download_duration_seconds` | Histogram | Image download and cache duration. |
| `echora_image_download_failures_total` | Counter | Total image download failures. |
| `echora_cache_operation_duration_seconds` | Histogram | Redis cache operation duration. |
| `echora_batcher_queue_wait_seconds` | Histogram | Time a search waited in a request batcher's queue before its batch call started, by `batcher` (`text_embedding`, `qdrant_query`). |
| `echora_batcher_batch_size` | Histogram | Searches in each batch call, by `batcher`. |
| `outbox_relay_rows_parked_total` | Counter | Outbox rows the PostgreSQL Service's relay parked after `RELAY_MAX_FAILURES` refused sends. Recorded as 0 when the relay is created, so the `OutboxRowParked` alert sees the first park after a restart (~~ECHO-106~~). |

Qdrant's own metrics (request latency inside Qdrant, CPU per collection, update
queue length, running optimizations, memory) come from Qdrant's `/metrics`
endpoint, which Prometheus scrapes as the `qdrant` job with
`per_collection=true`. In dev, `docker-compose.obs-link.yml` joins Qdrant to the
observability network so Prometheus can reach it. The "Echora Qdrant Overview"
dashboard shows them. Once Qdrant has an API key, `/metrics` needs it in the
`api-key` header (see the comment in `docker/observability/prometheus.yaml`).

NATS serves its numbers as JSON on its monitoring port (8222), which Prometheus
cannot read. In dev, `docker-compose.obs-link.yml` starts
[`prometheus-nats-exporter`](https://docs.nats.io/learn/monitoring/prometheus-and-dashboards),
which reads that port and serves Prometheus metrics on port 7777 with the `nats_`
prefix. Prometheus scrapes it as the `nats` job:

- `nats_varz_*` for the server: connections, memory, CPU, messages in and out.
- `nats_stream_*` and `nats_server_total_*` for the JetStream streams.
- `nats_consumer_*` for consumer lag (`num_pending`), in-flight messages and redeliveries, once the vector service's consumers exist.
- `nats_healthz_js_enabled_only_status_value`, which is 1 while `/healthz?js-enabled-only=true` answers `ok`.

The "NATS JetStream" and "NATS Servers" dashboards are the ones NATS publishes
with the exporter, pointed at this Prometheus. The `echora.nats` alert rules fire
when JetStream is unhealthy, when one of the three event streams stays missing, and when
a catalogue event reaches `ANIME_DLQ`.

### 4.3 Distributed Tracing

Echora uses **W3C Trace Context** for propagation.

#### Sampling Policy
- **Errors**: 100% of traces with an `ERROR` status are kept.
- **Slow Requests**: 100% of traces > 2s are kept.
- **Service Specific**: `echora-enrichment-service` is kept at 100% due to long-running jobs.
- **Baseline**: 10% probabilistic sampling for everything else.

#### Long-Running Jobs (Span Links)
For tasks exceeding 3 minutes (e.g., full re-indexing), we use **Span Links** instead of deep nesting to avoid massive trace trees.
```python
with create_linked_span("EnrichAnime", link_context=batch_context) as span:
    # New trace linked to parent, rather than child of parent
    ...
```

#### Trace-ID Exemplars (Metrics → Traces)
Histogram buckets in `libs/observability/metrics.py` (like `echora_rpc_duration_seconds`) are configured with a **TraceBasedExemplarFilter**. This captures a specific `trace_id` exemplar for observations. In Grafana, these appear as dots on the histogram—clicking one jumps you directly to the Tempo trace responsible for that specific latency sample.

### 4.4 Structured Logging

Every log line is emitted in JSON format and includes OTel context:
- `trace_id`: Correlates logs with Tempo traces.
- `span_id`: Identifies the specific span in the trace.
- `rpc_method`: Bound automatically via gRPC interceptor.

**PII Redaction**: API keys, passwords, and authorization headers are automatically redacted at the log emission tier.

### 4.5 Instrumentation Checklist

When adding a new service or RPC:
1.  **Call `setup_telemetry`** in `main.py` (MUST BE FIRST).
2.  **Use `AioServerInterceptor`** when creating the `grpc.aio.server()`.
3.  **Return a structured response** following the platform contract. The `AioServerInterceptor` automatically detects business-logic failures by checking:
    -   `response.success` (Boolean): Used by `EnrichmentService`.
    -   `response.healthy` (Boolean): Used by `Health` RPCs.
    -   `response.error` (Presence of field): Used by `VectorService` to return `ErrorDetails`.
4.  **Use `observability.registry`** for custom sub-spans or manual metrics if auto-instrumentation is insufficient.

### 4.6 Configuration Toggles

Services can be tuned via environment variables (see `ObservabilityConfig`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OTEL_ENABLED` | `true` | Global toggle for all telemetry signals. |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `http://localhost:4317` | Collector ingest address. |
| `OTEL_ENABLE_LOGGING` | `true` | Enable Structlog/OTel bridge. |
| `OTEL_ENABLE_TRACING` | `true` | Enable trace generation. |
| `OTEL_ENABLE_METRICS` | `true` | Enable metric aggregation. |
| `OTEL_ENABLE_GRPC_SERVER_INSTRUMENTATION` | `true` | Add `AioServerInterceptor` to the gRPC server (RPC spans and metrics). |
| `OTEL_ENABLE_GRPC_CLIENT_INSTRUMENTATION` | `true` | Enable gRPC client spans/headers. |
| `OTEL_ENABLE_AIOHTTP_CLIENT_INSTRUMENTATION` | `false` | Enable HTTP client spans/headers. |
| `OTEL_ENABLE_REDIS_INSTRUMENTATION` | `false` | Enable Redis client spans. |
| `OTEL_RECORD_QUERY_TEXT` | `false` | Put each search's query text on its span (`search.query_text`). It is user input, so keep it off where traces may hold personal data; dev compose turns it on. |

Every call the vector service makes to Qdrant gets a `qdrant.<call>` span from
`libs/qdrant_db/src/qdrant_db/tracing.py` whenever tracing is on; there is no
separate setting.

Each search span records what was asked: `search.has_text`, `search.has_image`,
`search.entity_type`, `search.limit`, `search.with_payload`, `search.filter_fields`
(field names only, once validated) and, when `OTEL_RECORD_QUERY_TEXT` is on,
`search.query_text`.

With batching on (`EMBED_BATCH_MAX_SIZE` or `QDRANT_QUERY_BATCH_MAX_SIZE` above 1),
one model or Qdrant call serves several searches. That call runs in its own
`batch.text_embedding` or `batch.qdrant_query` span, a separate trace with a link
to every search it served; each search's span links back to it. The model or
`qdrant.*` span sits under the batch span. In Tempo, open a search's span links
to reach the batch that served it.

---

## 5. Retention & Tiering

| Environment | Traces | Logs | Metrics |
|-------------|--------|------|---------|
| **Development** | 24h | 72h | 7d |
| **Staging** | 3d | 7d | 30d |
| **Production** | 7d (Sampled) | 30d (Indexed) | 90d (Downsampled) |

---

## 6. Future Integrations (Phase D)

The following integrations are pending implementation of NATS and Temporal:

- **NATS**: Context injection into headers for Publisher/Consumer patterns. ~~The outbox relay sends each row's stored `traceparent` as a NATS header (ECHO-106)~~, and the vector service will continue the trace from it (ECHO-114). NATS's own metrics are already scraped (see 4.2).
- **Temporal**: Workflow and Activity interceptors for end-to-end lineage.
- **Contract Tests**: Ensuring trace propagation across message brokers and task queues.

---

## 7. Troubleshooting Correlation

1. **Metrics → Traces**: In Grafana, click on a latency spike in a Prometheus graph to jump to the **Exemplar** trace in Tempo.
2. **Logs → Traces**: Click the `trace_id` field in any Loki log line to open the full trace journey.
3. **Traces → Logs**: Use the "Logs for this span" feature in Tempo to find all log events emitted during that specific operation.
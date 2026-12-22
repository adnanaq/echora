"""A throwaway PostgreSQL Service for the end-to-end tests.

The tests save and delete works, episodes and characters directly in the catalogue, so they
run against a catalogue of their own instead of the dev database: a private Docker network
with PostgreSQL, NATS and the PostgreSQL Service, all removed when the tests end. Pants
builds the service's image from the checkout first (``runtime_package_dependencies`` in
``BUILD``), so the tests run the code under test. The Enrichment Service stays the dev one,
since it keeps nothing between calls.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import uuid
from collections.abc import Generator
from dataclasses import dataclass

import pytest

CATALOGUE_IMAGE = "postgres-service-image:latest"
POSTGRES_IMAGE = "postgres:19-alpine"
NATS_IMAGE = "nats:2.15.3-alpine"
CATALOGUE_PORT = 8004
STARTUP_SECONDS = 90
# Each run labels what it starts with its process id. A run killed before its teardown
# leaves its containers behind; the next run removes those whose process is gone.
RUN_LABEL = "echora.e2e.pid"


def _run_docker(
    *args: str, stdin: str | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run one ``docker`` command.

    Args:
        *args: The command's arguments after ``docker``.
        stdin: Text sent to the command's standard input.
        check: Whether a failing command raises.

    Returns:
        The finished command with its output.

    Raises:
        subprocess.CalledProcessError: When ``check`` is set and the command fails.
    """
    docker_bin = shutil.which("docker") or "/usr/bin/docker"
    return subprocess.run(  # noqa: S603
        [docker_bin, *args], input=stdin, text=True, capture_output=True, check=check
    )


def _build_named_value_flags(flag: str, values: dict[str, str]) -> list[str]:
    """Turn names and values into command-line flags.

    Args:
        flag: The flag before each pair, such as ``-e`` for ``docker run`` or ``-v`` for
            ``psql``.
        values: Names and their values.

    Returns:
        One ``flag name=value`` pair per name.
    """
    return [
        part for name, value in values.items() for part in (flag, f"{name}={value}")
    ]


def _wait_until_ready(container: str, probe: list[str], service_name: str) -> None:
    """Run ``probe`` in ``container`` until it succeeds or the startup time runs out.

    Args:
        container: Container to run the probe in.
        probe: Command that succeeds once the service is ready.
        service_name: The service waited for, for the error message.

    Raises:
        RuntimeError: When the probe still fails after ``STARTUP_SECONDS``, with the
            container's last log lines.
    """
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if _run_docker("exec", container, *probe, check=False).returncode == 0:
            return
        time.sleep(1)
    logs = _run_docker("logs", "--tail", "20", container, check=False)
    raise RuntimeError(
        f"{service_name} in container {container} was not ready after {STARTUP_SECONDS} s; "
        f"its last log lines:\n{logs.stdout}{logs.stderr}"
    )


def _is_process_running(pid: int) -> bool:
    """Tell whether a process with ``pid`` exists on this machine.

    Args:
        pid: Process id to look for.

    Returns:
        Whether the process exists.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _remove_abandoned_runs() -> None:
    """Remove the containers and networks of earlier runs whose process is gone."""
    for kind in ("container", "network"):
        listing = _run_docker(
            kind, "ls", *(["-a"] if kind == "container" else []),
            "--filter", f"label={RUN_LABEL}",
            "--format", f'{{{{.ID}}}} {{{{.Label "{RUN_LABEL}"}}}}',
        ).stdout  # fmt: skip
        abandoned = [
            resource_id
            for resource_id, pid in (line.split() for line in listing.splitlines())
            if not _is_process_running(int(pid))
        ]
        if abandoned:
            _run_docker(
                *(["rm", "-f"] if kind == "container" else ["network", "rm"]),
                *abandoned,
            )


@dataclass(frozen=True)
class CatalogueService:
    """A running throwaway PostgreSQL Service and its database.

    Attributes:
        address: ``host:port`` of the service's gRPC server.
        postgres_container: Name of the container running its PostgreSQL.
    """

    address: str
    postgres_container: str

    def run_sql(self, sql: str, variables: dict[str, str] | None = None) -> str:
        """Run SQL in the catalogue database with ``psql`` and return its output.

        Args:
            sql: Statements to run; ``:'name'`` refers to a variable.
            variables: Values for the variables the statements refer to.

        Returns:
            ``psql``'s unaligned output, one row per line.
        """
        variable_flags = _build_named_value_flags("-v", variables or {})
        psql = [
            "psql",
            "-U",
            "postgres",
            "-d",
            "echora",
            "-v",
            "ON_ERROR_STOP=1",
            "-At",
        ]
        completed = _run_docker(
            "exec", "-i", self.postgres_container, *psql, *variable_flags, stdin=sql
        )
        return completed.stdout.strip()

    def find_graph_edge_problems(self) -> list[str]:
        """List the ways the catalogue's graph edges break the graph's rules.

        Every edge joins two stored nodes that are not deleted, and every edge between works
        but ``ADAPTATION`` has its reverse. The database itself refuses a second edge between
        two works and an edge of the wrong shape, so those need no check here.

        Returns:
            One ``rule: count`` entry per broken rule, or an empty list.
        """
        rule_queries = {
            "edges without a live node": (
                "SELECT count(*) FROM graph_edge e WHERE NOT EXISTS ("
                "SELECT 1 FROM anime WHERE id = e.from_id AND deleted_at IS NULL "
                "UNION ALL SELECT 1 FROM character WHERE id = e.from_id AND deleted_at IS NULL "
                "UNION ALL SELECT 1 FROM company WHERE id = e.from_id "
                "UNION ALL SELECT 1 FROM source_material WHERE id = e.from_id"
                ") OR NOT EXISTS ("
                "SELECT 1 FROM anime WHERE id = e.to_id AND deleted_at IS NULL "
                "UNION ALL SELECT 1 FROM character WHERE id = e.to_id AND deleted_at IS NULL "
                "UNION ALL SELECT 1 FROM company WHERE id = e.to_id "
                "UNION ALL SELECT 1 FROM source_material WHERE id = e.to_id)"
            ),
            "work edges without their reverse": (
                "SELECT count(*) FROM graph_edge e WHERE e.from_node_type = 'anime' "
                "AND e.to_node_type = 'anime' AND e.edge_type <> 'ADAPTATION' AND NOT EXISTS "
                "(SELECT 1 FROM graph_edge r WHERE r.from_id = e.to_id AND r.to_id = e.from_id)"
            ),
        }
        counts = {
            rule: int(self.run_sql(query)) for rule, query in rule_queries.items()
        }
        return [f"{rule}: {count}" for rule, count in counts.items() if count]


@pytest.fixture
def catalogue_service() -> Generator[CatalogueService]:
    """Start a PostgreSQL Service on an empty database for one test, and remove it afterwards.

    Each test gets its own, as each Rust database test gets its own database, so tests that
    store the same provider page never meet.

    PostgreSQL trusts every connection on the private network, so no password is needed.

    Yields:
        The running service.
    """
    _remove_abandoned_runs()
    run_label = f"{RUN_LABEL}={os.getpid()}"
    network = f"echora-e2e-{uuid.uuid4().hex[:8]}"
    postgres, nats, catalogue = (
        f"{network}-{part}" for part in ("postgres", "nats", "catalogue")
    )
    _run_docker("network", "create", "--label", run_label, network)
    try:
        postgres_env = {"POSTGRES_DB": "echora", "POSTGRES_HOST_AUTH_METHOD": "trust"}
        _run_docker(
            "run", "-d", "--name", postgres, "--network", network, "--label", run_label,
            *_build_named_value_flags("-e", postgres_env), POSTGRES_IMAGE,
        )  # fmt: skip
        _run_docker(
            "run", "-d", "--name", nats, "--network", network, "--label", run_label,
            NATS_IMAGE, "-js",
        )  # fmt: skip
        _wait_until_ready(
            postgres, ["pg_isready", "-U", "postgres", "-d", "echora"], "PostgreSQL"
        )
        catalogue_env = {
            "ENVIRONMENT": "development",
            # Every interface inside the container; the host publishes the port on 127.0.0.1.
            "POSTGRES_SERVICE_HOST": "0.0.0.0",  # noqa: S104
            "POSTGRES_SERVICE_PORT": str(CATALOGUE_PORT),
            "DATABASE_URL": f"postgres://postgres@{postgres}:5432/echora",
            "NATS_URL": f"nats://{nats}:4222",
            "OTEL_ENABLED": "false",
        }
        _run_docker(
            "run", "-d", "--name", catalogue, "--network", network, "--label", run_label,
            "-p", f"127.0.0.1::{CATALOGUE_PORT}", *_build_named_value_flags("-e", catalogue_env),
            CATALOGUE_IMAGE,
        )  # fmt: skip
        _wait_until_ready(
            catalogue,
            ["grpc_health_probe", f"-addr=localhost:{CATALOGUE_PORT}"],
            "The PostgreSQL Service",
        )
        published = _run_docker("port", catalogue, f"{CATALOGUE_PORT}/tcp").stdout
        yield CatalogueService(
            address=published.splitlines()[0], postgres_container=postgres
        )
    finally:
        _run_docker("rm", "-f", catalogue, nats, postgres, check=False)
        _run_docker("network", "rm", network, check=False)

"""Start seed-cleaning runs and read run status via EnrichmentService gRPC."""

import logging
import threading
from pathlib import Path
from types import TracebackType
from typing import Protocol, Self

import grpc
from enrichment_proto.v1 import enrichment_service_pb2, enrichment_service_pb2_grpc
from review_page.errors import EnrichmentServiceUnavailableError
from shared_proto.v1 import review_cases_pb2

logger = logging.getLogger(__name__)

_RPC_TIMEOUT_SECONDS = 5.0


class SeedCleaningRunClient(Protocol):
    """Start seed-cleaning runs and report active run status."""

    def start_run(self, seed_file: Path, data_dir: Path) -> review_cases_pb2.RunState:
        """Start a ``--no-fetch`` seed-cleaning run for ``seed_file`` in ``data_dir``.

        Args:
            seed_file: Path to the seed release JSON file.
            data_dir: Directory containing ``review.jsonl`` and run outputs.

        Returns:
            Current ``RunState`` protobuf message.
        """

    def get_run_state(self, data_dir: Path) -> review_cases_pb2.RunState:
        """Return the current run state for ``data_dir``.

        Args:
            data_dir: Directory containing ``review.jsonl`` and run outputs.

        Returns:
            Current ``RunState`` protobuf message.
        """


class GrpcSeedCleaningRunClient:
    """Call ``EnrichmentService/StartSeedCleaning`` and ``GetSeedCleaningStatus``."""

    def __init__(
        self,
        target_address: str,
        *,
        timeout_seconds: float = _RPC_TIMEOUT_SECONDS,
    ) -> None:
        """Configure the EnrichmentService target address and RPC timeout.

        Args:
            target_address: ``host:port`` address of the EnrichmentService server.
            timeout_seconds: Maximum seconds to wait for each RPC.
        """
        self._target_address = target_address
        self._timeout_seconds = timeout_seconds
        self._channel_lock = threading.Lock()
        self._channel: grpc.Channel | None = None
        self._stub: enrichment_service_pb2_grpc.EnrichmentServiceStub | None = None

    def start_run(self, seed_file: Path, data_dir: Path) -> review_cases_pb2.RunState:
        """Request ``StartSeedCleaning`` with ``no_fetch=True`` over gRPC.

        Args:
            seed_file: Path to the seed release JSON file.
            data_dir: Directory containing ``review.jsonl`` and run outputs.

        Returns:
            Current ``RunState`` returned by ``EnrichmentService``.
        """
        request = enrichment_service_pb2.StartSeedCleaningRequest(
            seed_file=str(seed_file),
            data_dir=str(data_dir),
            no_fetch=True,
        )
        try:
            return self._get_stub().StartSeedCleaning(
                request, timeout=self._timeout_seconds
            )
        except grpc.RpcError as error:
            logger.warning("EnrichmentService unavailable for start_run: %s", error)
            raise EnrichmentServiceUnavailableError(self._target_address) from error

    def get_run_state(self, data_dir: Path) -> review_cases_pb2.RunState:
        """Query ``GetSeedCleaningStatus`` over gRPC, returning idle on failure.

        Args:
            data_dir: Directory containing ``review.jsonl`` and run outputs.

        Returns:
            Current ``RunState``, or idle if ``EnrichmentService`` is unreachable.
        """
        request = enrichment_service_pb2.GetSeedCleaningStatusRequest(
            data_dir=str(data_dir)
        )
        try:
            return self._get_stub().GetSeedCleaningStatus(
                request, timeout=self._timeout_seconds
            )
        except grpc.RpcError as error:
            logger.warning("EnrichmentService unavailable for run state: %s", error)
            return review_cases_pb2.RunState(is_running=False)

    def close_channel(self) -> None:
        """Close the underlying gRPC channel when the client has opened one."""
        with self._channel_lock:
            if self._channel is not None:
                self._channel.close()
                self._channel = None
                self._stub = None

    def _get_stub(self) -> enrichment_service_pb2_grpc.EnrichmentServiceStub:
        with self._channel_lock:
            if self._stub is None:
                self._channel = grpc.insecure_channel(self._target_address)
                self._stub = enrichment_service_pb2_grpc.EnrichmentServiceStub(
                    self._channel
                )
            return self._stub

    def __enter__(self) -> Self:
        """Return the client for use in a context manager block.

        Returns:
            This ``GrpcSeedCleaningRunClient`` instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the gRPC channel when leaving a context manager block.

        Args:
            exc_type: Exception class raised inside the block, if any.
            exc_value: Exception instance raised inside the block, if any.
            traceback: Traceback for the raised exception, if any.
        """
        del exc_type, exc_value, traceback
        self.close_channel()

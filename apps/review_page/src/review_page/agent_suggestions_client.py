"""Read page answer suggestions from the AgentService gRPC server."""

import logging
import threading
from types import TracebackType
from typing import Protocol, Self

import grpc
from agent_proto.v1 import agent_service_pb2, agent_service_pb2_grpc
from review_page.models import AgentPageSuggestion
from work_matching import ReviewCase
from work_matching.review_case_messages import convert_case_to_message

logger = logging.getLogger(__name__)

_SUGGESTION_TIMEOUT_SECONDS = 5.0


class AgentSuggestionsClient(Protocol):
    """Fetch suggested placements for open pages of a review case."""

    def suggest_page_answers(self, case: ReviewCase) -> tuple[AgentPageSuggestion, ...]:
        """Return confident page suggestions for ``case``.

        Args:
            case: The open review case to request suggestions for.

        Returns:
            Tuple of ``AgentPageSuggestion`` items for the case's open pages.
        """


class GrpcAgentSuggestionsClient:
    """Call ``AgentService/SuggestPageAnswers`` over a persistent gRPC channel."""

    def __init__(
        self,
        target_address: str,
        *,
        timeout_seconds: float = _SUGGESTION_TIMEOUT_SECONDS,
    ) -> None:
        """Configure the gRPC target address and RPC timeout.

        Args:
            target_address: ``host:port`` address of the AgentService server.
            timeout_seconds: Maximum seconds to wait for ``SuggestPageAnswers``.
        """
        self._target_address = target_address
        self._timeout_seconds = timeout_seconds
        self._channel_lock = threading.Lock()
        self._channel: grpc.Channel | None = None
        self._stub: agent_service_pb2_grpc.AgentServiceStub | None = None

    def suggest_page_answers(self, case: ReviewCase) -> tuple[AgentPageSuggestion, ...]:
        """Request Jev's page suggestions for ``case``; return empty on failure.

        Args:
            case: The open review case to request suggestions for.

        Returns:
            Tuple of ``AgentPageSuggestion`` items, or empty if the service is
            unavailable or returns no suggestions.
        """
        request = agent_service_pb2.SuggestPageAnswersRequest(
            review_case=convert_case_to_message(case)
        )
        try:
            response = self._get_stub().SuggestPageAnswers(
                request, timeout=self._timeout_seconds
            )
        except grpc.RpcError as error:
            logger.warning("AgentService unavailable for %s: %s", case.case_name, error)
            return ()
        return tuple(
            AgentPageSuggestion(
                page_key=suggestion.page_key,
                answer_word=suggestion.answer_word,
                score=suggestion.score,
            )
            for suggestion in response.page_suggestions
        )

    def close_channel(self) -> None:
        """Close the underlying gRPC channel when the client has opened one."""
        with self._channel_lock:
            if self._channel is not None:
                self._channel.close()
                self._channel = None
                self._stub = None

    def _get_stub(self) -> agent_service_pb2_grpc.AgentServiceStub:
        with self._channel_lock:
            if self._stub is None:
                self._channel = grpc.insecure_channel(self._target_address)
                self._stub = agent_service_pb2_grpc.AgentServiceStub(self._channel)
            return self._stub

    def __enter__(self) -> Self:
        """Return the client for use in a context manager block.

        Returns:
            This ``GrpcAgentSuggestionsClient`` instance.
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

import asyncio
import socket
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import grpc
import httpx2
import pytest
from agent_proto.v1 import agent_service_pb2, agent_service_pb2_grpc
from agent_service import main as agent_main_module
from agent_service.agents import review_cases as review_cases_module
from agent_service.agents.review_cases import (
    ReviewCasesAgent,
    build_default_typesafe_client,
)
from agent_service.main import _register_sigterm_shutdown, build_grpc_server, serve
from common.config import AgentConfig, ObservabilityConfig, ServiceConfig, Settings
from common.config.settings import Environment
from grpc_health.v1 import health_pb2, health_pb2_grpc
from match_suggestions import (
    JEV_MODEL,
    PAIR_JUDGMENTS_FILE_NAME,
    QUESTION_VERSION,
    JsonlPairJudgmentStore,
    PairJudgment,
)
from pydantic import SecretStr
from review_page.agent_suggestions_client import GrpcAgentSuggestionsClient
from shared_proto.v1 import review_cases_pb2
from typesafe_sdk import (
    AsyncTypeSafeClient,
    TypeSafeAuthenticationError,
    TypeSafePermissionDeniedError,
)
from work_matching import (
    ProviderPage,
    ReviewCase,
    ReviewCaseKind,
    WorkEntry,
)
from work_matching.review_case_messages import convert_case_to_message


def _build_open_split_case() -> ReviewCase:
    first_page = ProviderPage(
        key="mal:anime:10",
        address="https://myanimelist.net/anime/10",
        titles=["Monster"],
        type="TV",
        year=2004,
    )
    second_page = ProviderPage(
        key="anilist:anime:19",
        address="https://anilist.co/anime/19",
        titles=["Monster"],
        type="TV",
        year=2004,
    )
    return ReviewCase(
        case_name="Monster [TV]",
        kind=ReviewCaseKind.SPLIT_WORK,
        reasons=(),
        decisions=(),
        entries={
            "mal:anime:10": WorkEntry(
                title="Monster",
                type="TV",
                year=2004,
                addresses_by_page_key={
                    "mal:anime:10": "https://myanimelist.net/anime/10"
                },
            ),
            "anilist:anime:19": WorkEntry(
                title="Monster",
                type="TV",
                year=2004,
                addresses_by_page_key={
                    "anilist:anime:19": "https://anilist.co/anime/19"
                },
            ),
        },
        pages=(first_page, second_page),
        placeable_page_keys=("mal:anime:10", "anilist:anime:19"),
        suggested_answer={"mal:anime:10": "work 1"},
    )


@pytest.mark.asyncio
async def test_suggest_page_answers_returns_stored_suggestions(tmp_path: Path) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    store.add_judgments(
        [
            PairJudgment(
                first_page_key="anilist:anime:19",
                second_page_key="mal:anime:10",
                question_version=QUESTION_VERSION,
                request_fingerprint="fp-1",
                is_same_franchise=0.95,
                is_same_work=0.92,
                is_first_work_part_of_second_work=0.05,
                is_second_work_part_of_first_work=0.04,
                judged_at=datetime.now(UTC),
            )
        ]
    )
    handler = ReviewCasesAgent(store)
    review_case = _build_open_split_case()
    request = agent_service_pb2.SuggestPageAnswersRequest(
        review_case=convert_case_to_message(review_case)
    )
    context = create_autospec(grpc.aio.ServicerContext, instance=True)

    response = await handler.suggest_page_answers(request, context)

    assert len(response.page_suggestions) == 1
    assert response.page_suggestions[0].page_key == "anilist:anime:19"
    assert response.page_suggestions[0].answer_word == "work 1"
    assert response.page_suggestions[0].score == pytest.approx(0.92)


@pytest.mark.asyncio
async def test_suggest_page_answers_answered_case_returns_empty(
    tmp_path: Path,
) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    handler = ReviewCasesAgent(store)
    answered_case = _build_open_split_case().model_copy(
        update={"answer": {"mal:anime:10": "work 1", "anilist:anime:19": "work 1"}}
    )
    request = agent_service_pb2.SuggestPageAnswersRequest(
        review_case=convert_case_to_message(answered_case)
    )
    context = create_autospec(grpc.aio.ServicerContext, instance=True)

    response = await handler.suggest_page_answers(request, context)

    assert list(response.page_suggestions) == []


@pytest.mark.asyncio
async def test_suggest_page_answers_missing_review_case_aborts(
    tmp_path: Path,
) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    handler = ReviewCasesAgent(store)
    request = agent_service_pb2.SuggestPageAnswersRequest()
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    with pytest.raises(RuntimeError, match="aborted"):
        await handler.suggest_page_answers(request, context)

    context.abort.assert_awaited_once_with(
        grpc.StatusCode.INVALID_ARGUMENT,
        "review_case must be provided",
    )


@pytest.mark.asyncio
async def test_suggest_page_answers_empty_entries_aborts(
    tmp_path: Path,
) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    handler = ReviewCasesAgent(store)
    invalid_message = review_cases_pb2.ReviewCase(case_name="bad")
    request = agent_service_pb2.SuggestPageAnswersRequest(review_case=invalid_message)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    with pytest.raises(RuntimeError, match="aborted"):
        await handler.suggest_page_answers(request, context)

    assert context.abort.await_args.args[0] == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
async def test_suggest_page_answers_invalid_review_case_aborts(
    tmp_path: Path,
) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    handler = ReviewCasesAgent(store)
    invalid_message = review_cases_pb2.ReviewCase(
        case_name="bad_case",
        doubled_provider_decisions=[
            review_cases_pb2.DoubledProviderDecision(
                provider="anilist",
                outcome="NOT_AN_OUTCOME",
            )
        ],
    )
    request = agent_service_pb2.SuggestPageAnswersRequest(review_case=invalid_message)
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    with pytest.raises(RuntimeError, match="aborted"):
        await handler.suggest_page_answers(request, context)

    assert context.abort.await_args.args[0] == grpc.StatusCode.INVALID_ARGUMENT
    assert "invalid review_case" in context.abort.await_args.args[1]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.mark.asyncio
async def test_grpc_suggest_page_answers_and_health_check_succeed(
    tmp_path: Path,
) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    store.add_judgments(
        [
            PairJudgment(
                first_page_key="anilist:anime:19",
                second_page_key="mal:anime:10",
                question_version=QUESTION_VERSION,
                request_fingerprint="fp-1",
                is_same_franchise=0.95,
                is_same_work=0.92,
                is_first_work_part_of_second_work=0.05,
                is_second_work_part_of_first_work=0.04,
                judged_at=datetime.now(UTC),
            )
        ]
    )
    port = _pick_free_port()
    settings = Settings(
        environment=Environment.DEVELOPMENT,
        service=ServiceConfig(agent_service_host="127.0.0.1", agent_service_port=port),
        agent=AgentConfig(agent_data_dir=tmp_path),
    )
    server, listen_address = await build_grpc_server(settings)
    assert listen_address == f"127.0.0.1:{port}"
    await server.start()
    try:
        async with grpc.aio.insecure_channel(listen_address) as channel:
            health_stub = health_pb2_grpc.HealthStub(channel)
            health_response = await health_stub.Check(
                health_pb2.HealthCheckRequest(service="agent_service.v1.AgentService")
            )
            assert health_response.status == health_pb2.HealthCheckResponse.SERVING

        with patch.object(
            grpc, "insecure_channel", wraps=grpc.insecure_channel
        ) as open_channel:
            client = GrpcAgentSuggestionsClient(listen_address)
            try:
                suggestions = await asyncio.to_thread(
                    client.suggest_page_answers, _build_open_split_case()
                )
                repeated_suggestions = await asyncio.to_thread(
                    client.suggest_page_answers, _build_open_split_case()
                )
            finally:
                client.close_channel()
        assert open_channel.call_count == 1
        assert len(suggestions) == 1
        assert repeated_suggestions == suggestions
        assert suggestions[0].page_key == "anilist:anime:19"
        assert suggestions[0].answer_word == "work 1"
        assert suggestions[0].score == pytest.approx(0.92)
    finally:
        await server.stop(grace=0)


def test_grpc_agent_suggestions_client_unreachable_returns_empty() -> None:
    closed_port = _pick_free_port()
    client = GrpcAgentSuggestionsClient(f"127.0.0.1:{closed_port}", timeout_seconds=0.2)
    try:
        assert client.suggest_page_answers(_build_open_split_case()) == ()
    finally:
        client.close_channel()


def test_grpc_agent_suggestions_client_reuses_single_channel_and_closes() -> None:
    channel = create_autospec(grpc.Channel, instance=True)
    with patch.object(
        grpc, "insecure_channel", return_value=channel, autospec=True
    ) as open_channel:
        client = GrpcAgentSuggestionsClient("127.0.0.1:8005", timeout_seconds=0.1)
        assert open_channel.call_count == 1
        client.close_channel()
        channel.close.assert_called_once_with()


def test_setup_observability_otel_disabled_configures_standard_logging() -> None:
    settings = Settings(
        environment=Environment.DEVELOPMENT,
        observability=ObservabilityConfig(otel_enabled=False),
    )
    with (
        patch.object(
            agent_main_module, "setup_standard_logging", autospec=True
        ) as setup_std,
        patch.object(agent_main_module, "setup_telemetry", autospec=True) as setup_otel,
    ):
        agent_main_module._setup_observability(settings)
    setup_std.assert_called_once_with(
        level=settings.service.log_level,
        log_format=settings.service.log_format,
    )
    setup_otel.assert_not_called()


@pytest.mark.asyncio
async def test_serve_and_sigterm_shutdown_stop_server(tmp_path: Path) -> None:
    port = _pick_free_port()
    settings = Settings(
        environment=Environment.DEVELOPMENT,
        service=ServiceConfig(agent_service_host="127.0.0.1", agent_service_port=port),
        agent=AgentConfig(agent_data_dir=tmp_path),
    )
    server = create_autospec(grpc.aio.Server, instance=True)

    with (
        patch.object(
            agent_main_module, "get_settings", return_value=settings, autospec=True
        ),
        patch.object(
            agent_main_module,
            "build_grpc_server",
            return_value=(server, f"127.0.0.1:{port}"),
            autospec=True,
        ),
        patch.object(agent_main_module, "stop_logging", autospec=True) as stop_log,
    ):
        await serve()

    server.start.assert_awaited_once()
    server.wait_for_termination.assert_awaited_once()
    server.stop.assert_awaited_once_with(grace=5)
    stop_log.assert_called_once()

    server.stop.reset_mock()
    event_loop = create_autospec(asyncio.AbstractEventLoop, instance=True)
    with patch.object(asyncio, "get_running_loop", return_value=event_loop):
        _register_sigterm_shutdown(server, grace=0)
    handle_sigterm = event_loop.add_signal_handler.call_args.args[1]
    assert callable(handle_sigterm)
    handle_sigterm()
    await asyncio.sleep(0)
    server.stop.assert_awaited_once_with(grace=0)


def test_register_sigterm_shutdown_unsupported_platform_logs_warning() -> None:
    server = create_autospec(grpc.aio.Server, instance=True)
    event_loop = create_autospec(asyncio.AbstractEventLoop, instance=True)
    event_loop.add_signal_handler.side_effect = NotImplementedError

    with patch.object(asyncio, "get_running_loop", return_value=event_loop):
        _register_sigterm_shutdown(server)


def test_main_invokes_asyncio_run() -> None:
    with patch.object(agent_main_module, "serve", autospec=True) as serve_fn:
        agent_main_module.main()
    serve_fn.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_judge_open_cases_missing_api_key_aborts_failed_precondition(
    tmp_path: Path,
) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    handler = ReviewCasesAgent(store, typesafe_api_key=None)
    request = agent_service_pb2.JudgeOpenCasesRequest(
        review_cases=[convert_case_to_message(_build_open_split_case())]
    )
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    with pytest.raises(RuntimeError, match="aborted"):
        await handler.judge_open_cases(request, context)

    context.abort.assert_awaited_once_with(
        grpc.StatusCode.FAILED_PRECONDITION,
        "TYPESAFE_API_KEY is not configured",
    )


@pytest.mark.asyncio
async def test_judge_open_cases_invalid_review_case_aborts(tmp_path: Path) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    handler = ReviewCasesAgent(store, typesafe_api_key="test-key")
    invalid_message = review_cases_pb2.ReviewCase(
        case_name="bad_case",
        doubled_provider_decisions=[
            review_cases_pb2.DoubledProviderDecision(
                provider="anilist",
                outcome="NOT_AN_OUTCOME",
            )
        ],
    )
    request = agent_service_pb2.JudgeOpenCasesRequest(review_cases=[invalid_message])
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    with pytest.raises(RuntimeError, match="aborted"):
        await handler.judge_open_cases(request, context)

    assert context.abort.await_args.args[0] == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
async def test_judge_open_cases_no_pair_requests_skips_client(
    tmp_path: Path,
) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    case = _build_open_split_case()
    client_factory_called = False

    @asynccontextmanager
    async def _client_factory(api_key: str):
        nonlocal client_factory_called
        client_factory_called = True
        yield create_autospec(AsyncTypeSafeClient, instance=True)

    handler = ReviewCasesAgent(
        store, typesafe_api_key="test-key", client_factory=_client_factory
    )
    answered_case = case.model_copy(update={"answer": {"anilist:anime:19": "work 1"}})
    request = agent_service_pb2.JudgeOpenCasesRequest(
        review_cases=[convert_case_to_message(answered_case)]
    )
    context = create_autospec(grpc.aio.ServicerContext, instance=True)

    response = await handler.judge_open_cases(request, context)

    assert response.judged_pair_count == 0
    assert client_factory_called is False


@pytest.mark.asyncio
async def test_judge_open_cases_judges_pairs_with_synopses_and_persists(
    tmp_path: Path,
) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    client = create_autospec(AsyncTypeSafeClient, instance=True)

    @asynccontextmanager
    async def _client_factory(api_key: str):
        assert api_key == "test-key"
        yield client

    handler = ReviewCasesAgent(
        store, typesafe_api_key="test-key", client_factory=_client_factory
    )
    request = agent_service_pb2.JudgeOpenCasesRequest(
        review_cases=[convert_case_to_message(_build_open_split_case())],
        synopses_by_page_key={"anilist:anime:19": "A great story."},
    )
    context = create_autospec(grpc.aio.ServicerContext, instance=True)

    with patch.object(
        review_cases_module,
        "judge_pair_requests",
        return_value=SimpleNamespace(
            judged_pair_count=1,
            failed_pair_count=0,
            input_token_count=321,
        ),
        autospec=True,
    ) as judge_fn:
        response = await handler.judge_open_cases(request, context)

    assert response.judged_pair_count == 1
    assert response.failed_pair_count == 0
    assert response.input_token_count == 321
    pair_requests = judge_fn.await_args.args[0]
    assert len(pair_requests) == 1
    assert pair_requests[0].pair_state["page_a"]["synopsis"] == "A great story."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (
            TypeSafeAuthenticationError(401, {"error": "bad key"}, httpx2.Headers()),
            grpc.StatusCode.UNAUTHENTICATED,
        ),
        (
            TypeSafePermissionDeniedError(
                403, {"error": "forbidden"}, httpx2.Headers()
            ),
            grpc.StatusCode.PERMISSION_DENIED,
        ),
    ],
)
async def test_judge_open_cases_auth_errors_abort_with_status(
    tmp_path: Path,
    error: Exception,
    expected_code: grpc.StatusCode,
) -> None:
    store = JsonlPairJudgmentStore(tmp_path / PAIR_JUDGMENTS_FILE_NAME)
    client = create_autospec(AsyncTypeSafeClient, instance=True)

    @asynccontextmanager
    async def _client_factory(api_key: str):
        yield client

    handler = ReviewCasesAgent(
        store, typesafe_api_key="test-key", client_factory=_client_factory
    )
    request = agent_service_pb2.JudgeOpenCasesRequest(
        review_cases=[convert_case_to_message(_build_open_split_case())]
    )
    context = create_autospec(grpc.aio.ServicerContext, instance=True)
    context.abort.side_effect = RuntimeError("aborted")

    with (
        patch.object(
            review_cases_module,
            "judge_pair_requests",
            side_effect=error,
            autospec=True,
        ),
        pytest.raises(RuntimeError, match="aborted"),
    ):
        await handler.judge_open_cases(request, context)

    assert context.abort.await_args.args[0] == expected_code


def test_build_default_typesafe_client_returns_client() -> None:
    with patch.object(
        review_cases_module, "AsyncTypeSafeClient", autospec=True
    ) as client_cls:
        client = build_default_typesafe_client("secret-key")
    client_cls.assert_called_once_with(api_key="secret-key", model=JEV_MODEL)
    assert client is client_cls.return_value


@pytest.mark.asyncio
async def test_grpc_judge_open_cases_via_adapter_succeeds(tmp_path: Path) -> None:
    port = _pick_free_port()
    settings = Settings(
        environment=Environment.DEVELOPMENT,
        service=ServiceConfig(agent_service_host="127.0.0.1", agent_service_port=port),
        agent=AgentConfig(
            agent_data_dir=tmp_path, typesafe_api_key=SecretStr("test-key")
        ),
    )
    server, listen_address = await build_grpc_server(settings)
    await server.start()
    try:
        async with grpc.aio.insecure_channel(listen_address) as channel:
            stub = agent_service_pb2_grpc.AgentServiceStub(channel)
            answered_case = _build_open_split_case().model_copy(
                update={"answer": {"anilist:anime:19": "work 1"}}
            )
            response = await stub.JudgeOpenCases(
                agent_service_pb2.JudgeOpenCasesRequest(
                    review_cases=[convert_case_to_message(answered_case)]
                )
            )
            assert response.judged_pair_count == 0
    finally:
        await server.stop(grace=0)

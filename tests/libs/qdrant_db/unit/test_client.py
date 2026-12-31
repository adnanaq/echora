import asyncio
import json
from datetime import UTC, datetime
from typing import cast
from unittest.mock import AsyncMock, create_autospec, patch

import httpx
import pydantic
import pytest
import pytest_asyncio
from common.config import get_settings
from observability.registry import ObservabilityRegistry
from opentelemetry import trace
from opentelemetry.metrics import Counter, Histogram
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)
from qdrant_client.http.models import (
    CollectionInfo,
    CollectionStatus,
    CountResult,
    QueryResponse,
    Record,
    ScoredPoint,
)
from qdrant_client.models import (
    OverwritePayloadOperation,
    QuantizationSearchParams,
    SearchParams,
    SetPayloadOperation,
    SparseVector,
)
from qdrant_db import QdrantClient
from qdrant_db.collection.manager import QdrantCollectionManager
from qdrant_db.errors import DuplicateUpdateError, PermanentQdrantError
from qdrant_db.qdrant_models import (
    BatchPayloadUpdate,
    BatchVectorUpdate,
    SearchFilterCondition,
    SearchRequest,
    SparseVectorPayload,
)
from vector_db_interface import VectorDocument


@pytest_asyncio.fixture
async def qdrant_client() -> QdrantClient:
    settings = get_settings()
    async_client = create_autospec(AsyncQdrantClient, instance=True)

    with patch.object(QdrantCollectionManager, "initialize_collection", autospec=True):
        client = await QdrantClient.create(
            config=settings.qdrant,
            async_qdrant_client=async_client,
        )

    return client


@pytest_asyncio.fixture
async def sparse_qdrant_client() -> QdrantClient:
    settings = get_settings()
    sparse_config = settings.qdrant.model_copy(
        deep=True,
        update={
            "sparse_vector_names": ["text_sparse_vector"],
            "primary_sparse_vector_name": "text_sparse_vector",
        },
    )
    async_client = create_autospec(AsyncQdrantClient, instance=True)

    with patch.object(QdrantCollectionManager, "initialize_collection", autospec=True):
        client = await QdrantClient.create(
            config=sparse_config,
            async_qdrant_client=async_client,
        )

    return client


@pytest.mark.asyncio
async def test_search_text_only_returns_hits_from_query_points(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(
        points=[
            ScoredPoint(
                version=0,
                id="anime-123",
                payload={"title": "Naruto"},
                score=0.91,
            )
        ]
    )

    request = SearchRequest(text_embedding=[0.1] * 1024, limit=5)
    results = await qdrant_client.search(request)

    assert len(results) == 1
    assert results[0].id == "anime-123"
    assert results[0].payload["title"] == "Naruto"
    assert results[0].score == pytest.approx(0.91)


@pytest.mark.asyncio
async def test_search_text_and_image_sends_prefetch_fusion_query(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(points=[])

    request = SearchRequest(
        text_embedding=[0.1] * 1024,
        image_embedding=[0.2] * 768,
        limit=10,
    )
    await qdrant_client.search(request)

    call = async_client.query_points.call_args.kwargs
    assert call["prefetch"]
    assert call["query"] is not None


@pytest.mark.asyncio
async def test_search_sparse_only_returns_hits_from_query_points(
    sparse_qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, sparse_qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(
        points=[
            ScoredPoint(
                version=0,
                id="anime-123",
                payload={"title": "Naruto"},
                score=0.83,
            )
        ]
    )

    request = SearchRequest(
        sparse_embedding=SparseVectorPayload(indices=[1, 5], values=[0.7, 0.3]),
        limit=5,
    )
    results = await sparse_qdrant_client.search(request)

    assert len(results) == 1
    assert results[0].id == "anime-123"
    call = async_client.query_points.call_args.kwargs
    assert call["using"] == "text_sparse_vector"
    assert isinstance(call["query"], SparseVector)


@pytest.mark.asyncio
async def test_search_text_and_sparse_sends_two_prefetch_branches(
    sparse_qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, sparse_qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(points=[])

    request = SearchRequest(
        text_embedding=[0.1] * 1024,
        sparse_embedding=SparseVectorPayload(indices=[1, 4], values=[0.9, 0.2]),
        limit=10,
    )
    await sparse_qdrant_client.search(request)

    call = async_client.query_points.call_args.kwargs
    assert len(call["prefetch"]) == 2
    assert call["query"] is not None


@pytest.mark.asyncio
async def test_add_documents_sparse_payload_converts_to_sparse_vector(
    sparse_qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, sparse_qdrant_client._async_client)
    async_client.upsert.return_value = None

    result = await sparse_qdrant_client.add_documents(
        documents=[
            VectorDocument(
                id="anime-123",
                vectors={
                    "text_vector": [0.1] * 1024,
                    "text_sparse_vector": {"indices": [1, 5], "values": [0.9, 0.4]},
                },
                payload={"title": "Naruto", "entity_type": "anime"},
            )
        ],
        batch_size=1,
    )

    assert result.successful == 1
    call = async_client.upsert.call_args.kwargs
    points = call["points"]
    assert len(points) == 1
    assert isinstance(points[0].vector["text_sparse_vector"], SparseVector)


@pytest.mark.asyncio
async def test_update_vectors_duplicate_with_last_wins_keeps_last_update(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.update_vectors.return_value = None

    result = await qdrant_client.update_vectors(
        updates=[
            BatchVectorUpdate(
                point_id="550e8400-e29b-41d4-a716-446655440000",
                vector_name="text_vector",
                vector_data=[0.1] * 1024,
            ),
            BatchVectorUpdate(
                point_id="550e8400-e29b-41d4-a716-446655440000",
                vector_name="text_vector",
                vector_data=[0.2] * 1024,
            ),
        ],
        dedup_policy="last-wins",
    )

    assert result.successful == 1
    assert result.failed == 0
    assert result.duplicates_removed == 1
    assert async_client.update_vectors.call_count == 1


@pytest.mark.asyncio
async def test_update_vectors_duplicate_with_fail_policy_raises_duplicate_update_error(
    qdrant_client: QdrantClient,
) -> None:
    with pytest.raises(DuplicateUpdateError):
        await qdrant_client.update_vectors(
            updates=[
                BatchVectorUpdate(
                    point_id="550e8400-e29b-41d4-a716-446655440000",
                    vector_name="text_vector",
                    vector_data=[0.1] * 1024,
                ),
                BatchVectorUpdate(
                    point_id="550e8400-e29b-41d4-a716-446655440000",
                    vector_name="text_vector",
                    vector_data=[0.2] * 1024,
                ),
            ],
            dedup_policy="fail",
        )


@pytest.mark.asyncio
async def test_update_payload_merge_uses_set_payload_operation(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.batch_update_points.return_value = None

    result = await qdrant_client.update_payload(
        updates=[
            BatchPayloadUpdate(
                point_id="550e8400-e29b-41d4-a716-446655440000",
                payload={"title": "A"},
            )
        ],
        mode="merge",
    )

    assert result.successful == 1
    call = async_client.batch_update_points.call_args.kwargs
    operations = call["update_operations"]
    assert len(operations) == 1
    assert isinstance(operations[0], SetPayloadOperation)


@pytest.mark.asyncio
async def test_update_payload_unknown_mode_raises_validation_error(
    qdrant_client: QdrantClient,
) -> None:
    with pytest.raises(pydantic.ValidationError, match="mode"):
        await qdrant_client.update_payload(
            updates=[BatchPayloadUpdate(point_id="p1", payload={"title": "A"})],
            mode="replace",  # ty: ignore[invalid-argument-type]
        )


@pytest.mark.asyncio
async def test_update_payload_overwrite_uses_overwrite_operation(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.batch_update_points.return_value = None

    result = await qdrant_client.update_payload(
        updates=[
            BatchPayloadUpdate(
                point_id="550e8400-e29b-41d4-a716-446655440000",
                payload={"title": "A"},
            )
        ],
        mode="overwrite",
    )

    assert result.successful == 1
    call = async_client.batch_update_points.call_args.kwargs
    operations = call["update_operations"]
    assert len(operations) == 1
    assert isinstance(operations[0], OverwritePayloadOperation)


@pytest.mark.asyncio
async def test_get_stats_collection_created_at_returns_json_serializable_stats(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.get_collection.return_value = CollectionInfo.model_construct(
        status=CollectionStatus.GREEN,
        created_at=datetime(2026, 12, 10, tzinfo=UTC),
    )
    async_client.count.return_value = CountResult(count=42)

    stats = await qdrant_client.get_stats()

    assert stats["created_at"] == "2026-12-10T00:00:00Z"
    assert stats["status"] == "green"
    assert json.loads(json.dumps(stats))["total_documents"] == 42
    assert async_client.count.call_args.kwargs["exact"] is False


def test_search_filter_condition_invalid_range_raises_value_error() -> None:
    with pytest.raises(ValueError):
        SearchFilterCondition(field="score", operator="range", value={})


def test_search_request_without_embedding_raises_value_error() -> None:
    with pytest.raises(ValueError):
        SearchRequest(limit=10)


def test_search_request_sparse_embedding_only_is_accepted() -> None:
    request = SearchRequest(
        sparse_embedding=SparseVectorPayload(indices=[1], values=[0.2]), limit=5
    )
    assert request.sparse_embedding is not None
    assert request.sparse_embedding.indices == [1]


def test_search_request_sparse_length_mismatch_raises_value_error() -> None:
    with pytest.raises(ValueError):
        SearchRequest(
            sparse_embedding=SparseVectorPayload(indices=[1, 2], values=[0.2]),
            limit=5,
        )


@pytest.mark.asyncio
async def test_initialize_collection_missing_collection_creates_it_with_sparse_vectors() -> (
    None
):
    settings = get_settings()
    sparse_config = settings.qdrant.model_copy(
        deep=True,
        update={
            "sparse_vector_names": ["text_sparse_vector"],
            "primary_sparse_vector_name": "text_sparse_vector",
        },
    )
    async_client = create_autospec(AsyncQdrantClient, instance=True)
    async_client.collection_exists.return_value = False
    async_client.create_collection.return_value = True

    client = QdrantClient(config=sparse_config, async_qdrant_client=async_client)
    await client.create_collection()

    call = async_client.create_collection.call_args.kwargs
    assert call["sparse_vectors_config"] is not None
    assert "text_sparse_vector" in call["sparse_vectors_config"]


@pytest.mark.asyncio
async def test_search_telemetry_raises_still_returns_hits(
    qdrant_client: QdrantClient,
) -> None:
    telemetry = create_autospec(ObservabilityRegistry, instance=True)
    telemetry.DB_QUERY_DURATION = create_autospec(Histogram, instance=True)
    telemetry.DB_QUERY_DURATION.record.side_effect = RuntimeError("telemetry boom")
    telemetry.DB_ERRORS = create_autospec(Counter, instance=True)
    telemetry.DB_ERRORS.add.side_effect = RuntimeError("telemetry boom")
    qdrant_client._telemetry = telemetry

    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(
        points=[
            ScoredPoint(version=0, id="anime-1", payload={"title": "Naruto"}, score=0.9)
        ]
    )

    from qdrant_db.qdrant_models import SearchRequest

    results = await qdrant_client.search(
        SearchRequest(text_embedding=[0.1] * 1024, limit=1)
    )
    assert len(results) == 1
    assert results[0].id == "anime-1"


@pytest.mark.asyncio
async def test_add_documents_batch_size_zero_raises_validation_error(
    qdrant_client: QdrantClient,
) -> None:
    with pytest.raises(pydantic.ValidationError, match="batch_size"):
        await qdrant_client.add_documents(
            documents=[
                VectorDocument(
                    id="anime-1",
                    vectors={"text_vector": [0.1] * 1024},
                    payload={},
                )
            ],
            batch_size=0,
        )


@pytest.mark.asyncio
async def test_add_documents_transient_failure_retries_and_succeeds(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.upsert.side_effect = [ConnectionError("temporary"), None]

    result = await qdrant_client.add_documents(
        documents=[
            VectorDocument(
                id="anime-1",
                vectors={"text_vector": [0.1] * 1024},
                payload={},
            )
        ],
        max_retries=1,
        retry_delay=0.0,
    )

    assert result.successful == 1
    assert async_client.upsert.call_count == 2


@pytest.mark.asyncio
async def test_add_documents_broken_response_retries_and_succeeds(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.upsert.side_effect = [
        ResponseHandlingException(ValueError("decode error")),
        None,
    ]

    result = await qdrant_client.add_documents(
        documents=[
            VectorDocument(
                id="anime-1",
                vectors={"text_vector": [0.1] * 1024},
                payload={},
            )
        ],
        max_retries=1,
        retry_delay=0.0,
    )

    assert result.successful == 1
    assert async_client.upsert.call_count == 2


@pytest.mark.asyncio
async def test_add_documents_bad_request_raises_permanent_error_without_retry(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.upsert.side_effect = UnexpectedResponse(
        400, "Bad Request", b"", httpx.Headers()
    )

    with pytest.raises(PermanentQdrantError):
        await qdrant_client.add_documents(
            documents=[
                VectorDocument(
                    id="anime-1",
                    vectors={"text_vector": [0.1] * 1024},
                    payload={},
                )
            ],
            max_retries=1,
            retry_delay=0.0,
        )

    assert async_client.upsert.call_count == 1


@pytest.mark.asyncio
async def test_add_documents_every_retry_fails_raises_permanent_error(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.upsert.side_effect = ConnectionError("always fails")

    with pytest.raises(PermanentQdrantError):
        await qdrant_client.add_documents(
            documents=[
                VectorDocument(
                    id="anime-1",
                    vectors={"text_vector": [0.1] * 1024},
                    payload={},
                )
            ],
            max_retries=1,
            retry_delay=0.0,
        )


@pytest.mark.asyncio
async def test_search_entity_type_adds_entity_type_filter(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(points=[])

    await qdrant_client.search(
        SearchRequest(text_embedding=[0.1] * 1024, limit=5, entity_type="anime")
    )

    call = async_client.query_points.call_args.kwargs
    qdrant_filter = call["query_filter"]
    assert qdrant_filter is not None
    assert any(getattr(c, "key", None) == "entity_type" for c in qdrant_filter.must)


@pytest.mark.asyncio
async def test_search_score_threshold_forwards_it_to_query_points(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(points=[])

    await qdrant_client.search(
        SearchRequest(text_embedding=[0.1] * 1024, limit=5, score_threshold=0.75)
    )

    call = async_client.query_points.call_args.kwargs
    assert call["score_threshold"] == pytest.approx(0.75)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_payload", [True, False])
async def test_search_single_vector_forwards_payload_choice(
    qdrant_client: QdrantClient, with_payload: bool
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(points=[])

    await qdrant_client.search(
        SearchRequest(text_embedding=[0.1] * 1024, limit=5, with_payload=with_payload)
    )

    assert async_client.query_points.call_args.kwargs["with_payload"] is with_payload


@pytest.mark.asyncio
@pytest.mark.parametrize("with_payload", [True, False])
async def test_search_fusion_forwards_payload_choice(
    sparse_qdrant_client: QdrantClient, with_payload: bool
) -> None:
    async_client = cast(AsyncMock, sparse_qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(points=[])

    await sparse_qdrant_client.search(
        SearchRequest(
            text_embedding=[0.1] * 1024,
            sparse_embedding=SparseVectorPayload(indices=[1, 4], values=[0.9, 0.2]),
            limit=10,
            with_payload=with_payload,
        )
    )

    assert async_client.query_points.call_args.kwargs["with_payload"] is with_payload


def test_search_request_payload_choice_unset_defaults_to_true() -> None:
    assert SearchRequest(text_embedding=[0.1] * 1024).with_payload is True


@pytest.mark.asyncio
async def test_get_by_id_missing_point_returns_none(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.retrieve.return_value = []

    result = await qdrant_client.get_by_id("nonexistent-id")

    assert result is None


@pytest.mark.asyncio
async def test_get_by_id_existing_point_returns_id_and_payload(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    fake_point = Record(id="abc", payload={"title": "Bebop"}, vector=None)
    async_client.retrieve.return_value = [fake_point]

    result = await qdrant_client.get_by_id("abc")

    assert result is not None
    assert result["id"] == "abc"
    assert result["payload"] == {"title": "Bebop"}
    assert "vector" not in result


@pytest.mark.asyncio
async def test_get_by_id_with_vectors_includes_vector(
    qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    fake_vector = {"text_vector": [0.1, 0.2]}
    fake_point = Record(id="abc", payload={"title": "Bebop"}, vector=fake_vector)
    async_client.retrieve.return_value = [fake_point]

    result = await qdrant_client.get_by_id("abc", with_vectors=True)

    assert result is not None
    assert result["vector"] == fake_vector


@pytest.mark.asyncio
async def test_update_vectors_sparse_data_converts_to_sparse_vector(
    sparse_qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, sparse_qdrant_client._async_client)
    async_client.update_vectors.return_value = None

    result = await sparse_qdrant_client.update_vectors(
        updates=[
            BatchVectorUpdate(
                point_id="550e8400-e29b-41d4-a716-446655440000",
                vector_name="text_sparse_vector",
                vector_data={"indices": [1, 3], "values": [0.8, 0.6]},
            )
        ]
    )

    assert result.successful == 1
    call = async_client.update_vectors.call_args.kwargs
    points = call["points"]
    assert isinstance(points[0].vector["text_sparse_vector"], SparseVector)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_args",
    [
        {"text_embedding": [0.1] * 1024},
        {"text_embedding": [0.1] * 1024, "image_embedding": [0.2] * 768},
    ],
    ids=["single_vector", "fusion"],
)
async def test_search_unbatched_records_query_points_span(
    qdrant_client: QdrantClient, request_args: dict, span_exporter: InMemorySpanExporter
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(points=[])
    span_exporter.clear()

    await qdrant_client.search(SearchRequest(limit=5, **request_args))

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "qdrant.query_points"
    assert span.kind is trace.SpanKind.CLIENT
    assert span.attributes["db.system"] == "qdrant"
    assert span.attributes["db.collection.name"] == qdrant_client.collection_name


@pytest_asyncio.fixture
async def batching_client() -> QdrantClient:
    settings = get_settings()
    batching_config = settings.qdrant.model_copy(
        deep=True,
        update={
            "sparse_vector_names": ["text_sparse_vector"],
            "primary_sparse_vector_name": "text_sparse_vector",
            "qdrant_query_batch_max_size": 16,
            "qdrant_query_batch_max_wait_ms": 5.0,
        },
    )
    with patch.object(QdrantCollectionManager, "initialize_collection", autospec=True):
        client = await QdrantClient.create(
            config=batching_config,
            async_qdrant_client=create_autospec(AsyncQdrantClient, instance=True),
        )
    yield client
    await client.close()


def _hybrid_request(point_id: int) -> SearchRequest:
    return SearchRequest(
        text_embedding=[0.1] * 1024,
        sparse_embedding=SparseVectorPayload(indices=[point_id], values=[1.0]),
        limit=10,
        with_payload=False,
    )


@pytest.mark.asyncio
async def test_search_concurrent_searches_share_one_query_batch_call(
    batching_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, batching_client._async_client)
    async_client.query_batch_points.side_effect = lambda collection_name, requests: [
        QueryResponse(
            points=[
                ScoredPoint(
                    version=0,
                    id=request.prefetch[1].query.indices[0],
                    score=0.5,
                    payload=None,
                )
            ]
        )
        for request in requests
    ]

    results = await asyncio.gather(
        *(batching_client.search(_hybrid_request(point_id)) for point_id in (1, 2, 3))
    )

    assert async_client.query_batch_points.call_count == 1
    assert len(async_client.query_batch_points.call_args.kwargs["requests"]) == 3
    assert [[hit.id for hit in hits] for hits in results] == [["1"], ["2"], ["3"]]
    async_client.query_points.assert_not_called()


@pytest.mark.asyncio
async def test_search_batched_searches_record_batch_size_on_span(
    batching_client: QdrantClient,
    span_exporter: InMemorySpanExporter,
) -> None:
    async_client = cast(AsyncMock, batching_client._async_client)
    async_client.query_batch_points.side_effect = lambda collection_name, requests: [
        QueryResponse(points=[]) for _ in requests
    ]
    span_exporter.clear()

    await asyncio.gather(
        *(batching_client.search(_hybrid_request(point_id)) for point_id in (1, 2))
    )

    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    span = spans["qdrant.query_batch_points"]
    assert span.attributes["db.operation.batch.size"] == 2
    assert span.parent is not None
    assert span.parent.span_id == spans["batch.qdrant_query"].context.span_id


@pytest.mark.asyncio
async def test_search_lone_batched_search_records_no_batch_size(
    batching_client: QdrantClient,
    span_exporter: InMemorySpanExporter,
) -> None:
    async_client = cast(AsyncMock, batching_client._async_client)
    async_client.query_batch_points.side_effect = lambda collection_name, requests: [
        QueryResponse(points=[]) for _ in requests
    ]
    span_exporter.clear()

    await batching_client.search(_hybrid_request(1))

    spans = {span.name: span for span in span_exporter.get_finished_spans()}
    assert (
        "db.operation.batch.size" not in spans["qdrant.query_batch_points"].attributes
    )


def test_qdrant_config_query_batching_defaults_to_off() -> None:
    assert get_settings().qdrant.qdrant_query_batch_max_size == 1


@pytest.mark.asyncio
async def test_get_by_id_records_retrieve_span(
    qdrant_client: QdrantClient,
    span_exporter: InMemorySpanExporter,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.retrieve.return_value = []
    span_exporter.clear()

    await qdrant_client.get_by_id("abc")

    (span,) = span_exporter.get_finished_spans()
    assert span.name == "qdrant.retrieve"
    assert span.attributes["db.collection.name"] == qdrant_client.collection_name


@pytest_asyncio.fixture
async def tuned_search_client() -> QdrantClient:
    settings = get_settings()
    tuned_config = settings.qdrant.model_copy(
        deep=True,
        update={
            "sparse_vector_names": ["text_sparse_vector"],
            "primary_sparse_vector_name": "text_sparse_vector",
            "qdrant_search_hnsw_ef": 512,
            "qdrant_search_rescore": True,
            "qdrant_search_oversampling": 4.0,
        },
    )
    with patch.object(QdrantCollectionManager, "initialize_collection", autospec=True):
        return await QdrantClient.create(
            config=tuned_config,
            async_qdrant_client=create_autospec(AsyncQdrantClient, instance=True),
        )


TUNED_SEARCH_PARAMS = SearchParams(
    hnsw_ef=512,
    quantization=QuantizationSearchParams(rescore=True, oversampling=4.0),
)


@pytest.mark.asyncio
async def test_search_hybrid_sends_search_params_on_dense_branch_only(
    tuned_search_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, tuned_search_client._async_client)
    async_client.query_points.return_value = QueryResponse(points=[])

    await tuned_search_client.search(
        SearchRequest(
            text_embedding=[0.1] * 1024,
            sparse_embedding=SparseVectorPayload(indices=[1], values=[0.9]),
            limit=10,
        )
    )

    prefetch = async_client.query_points.call_args.kwargs["prefetch"]
    assert [(branch.using, branch.params) for branch in prefetch] == [
        ("text_vector", TUNED_SEARCH_PARAMS),
        ("text_sparse_vector", None),
    ]


@pytest.mark.asyncio
async def test_search_text_only_sends_search_params(
    tuned_search_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, tuned_search_client._async_client)
    async_client.query_points.return_value = QueryResponse(points=[])

    await tuned_search_client.search(
        SearchRequest(text_embedding=[0.1] * 1024, limit=5)
    )

    assert async_client.query_points.call_args.kwargs["search_params"] == (
        TUNED_SEARCH_PARAMS
    )


@pytest.mark.asyncio
async def test_search_default_settings_sends_no_search_params(
    sparse_qdrant_client: QdrantClient,
) -> None:
    async_client = cast(AsyncMock, sparse_qdrant_client._async_client)
    async_client.query_points.return_value = QueryResponse(points=[])

    await sparse_qdrant_client.search(
        SearchRequest(
            text_embedding=[0.1] * 1024,
            sparse_embedding=SparseVectorPayload(indices=[1], values=[0.9]),
            limit=10,
        )
    )

    call = async_client.query_points.call_args.kwargs
    assert call["search_params"] is None
    assert all(branch.params is None for branch in call["prefetch"])


def test_qdrant_client_properties_expose_configured_settings(
    qdrant_client: QdrantClient,
) -> None:
    config = qdrant_client.config
    assert qdrant_client.collection_name == config.qdrant_collection_name
    assert (
        qdrant_client.vector_size
        == config.vector_names[config.primary_text_vector_name]
    )
    assert qdrant_client.indexed_fields == frozenset(
        config.qdrant_indexed_payload_fields.keys()
    )
    assert (
        qdrant_client.image_vector_size
        == config.vector_names[config.primary_image_vector_name]
    )
    assert qdrant_client.distance_metric == config.qdrant_distance_metric
    assert qdrant_client.connection_url == config.qdrant_url
    assert qdrant_client.text_vector_name == config.primary_text_vector_name
    assert qdrant_client.image_vector_name == config.primary_image_vector_name
    assert qdrant_client.sparse_vector_name == config.primary_sparse_vector_name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("collection_answer", "is_healthy"),
    [([True], True), ([False], False), (RuntimeError("down"), False)],
    ids=["collection_present", "collection_missing", "qdrant_down"],
)
async def test_health_check_reports_whether_collection_answers(
    collection_answer: list[bool] | Exception,
    is_healthy: bool,
    qdrant_client: QdrantClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.collection_exists.side_effect = collection_answer

    assert await qdrant_client.health_check() is is_healthy
    assert ("Health check failed" in caplog.text) is not is_healthy


@pytest.mark.asyncio
async def test_empty_batch_operations_return_zero_summaries(
    qdrant_client: QdrantClient,
) -> None:
    add_summary = await qdrant_client.add_documents([])
    vec_summary = await qdrant_client.update_vectors([])
    payload_summary = await qdrant_client.update_payload([])

    assert (add_summary.total, vec_summary.total, payload_summary.total) == (0, 0, 0)


@pytest.mark.asyncio
async def test_search_expansion_without_primary_embedding_raises_validation_error(
    qdrant_client: QdrantClient,
) -> None:
    from qdrant_db.errors import ValidationError as QdrantValidationError

    request = SearchRequest.model_construct(
        text_embedding=None,
        image_embedding=None,
        sparse_embedding=None,
        expanded_text_embeddings=[[0.1] * 1024],
        entity_type=None,
        limit=5,
        score_threshold=None,
        filters=[],
        fusion_method="rrf",
        with_payload=True,
        query_text=None,
    )

    with pytest.raises(QdrantValidationError, match="at least two embeddings"):
        await qdrant_client.search(request)


@pytest.mark.asyncio
async def test_lifecycle_delegates_forward_to_collection_manager(
    qdrant_client: QdrantClient,
) -> None:
    collection_manager = create_autospec(QdrantCollectionManager, instance=True)
    collection_manager.collection_exists.return_value = False
    collection_manager.delete_collection.return_value = True
    collection_manager.clear_index.return_value = True
    collection_manager.setup_payload_indexes.return_value = None
    qdrant_client._collection_manager = collection_manager

    assert await qdrant_client.collection_exists() is False
    assert await qdrant_client.delete_collection() is True
    assert await qdrant_client.clear_index() is True
    await qdrant_client.setup_payload_indexes()

    collection_manager.collection_exists.assert_awaited_once_with()
    collection_manager.delete_collection.assert_awaited_once_with()
    collection_manager.clear_index.assert_awaited_once_with()
    collection_manager.setup_payload_indexes.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_search_error_records_db_errors_telemetry_and_reraises(
    qdrant_client: QdrantClient,
) -> None:
    error_counter = create_autospec(Counter, instance=True)
    duration_histogram = create_autospec(Histogram, instance=True)
    qdrant_client._telemetry = type(
        "Telemetry",
        (),
        {"DB_ERRORS": error_counter, "DB_QUERY_DURATION": duration_histogram},
    )()
    async_client = cast(AsyncMock, qdrant_client._async_client)
    async_client.query_points.side_effect = RuntimeError("search failed")

    with pytest.raises(RuntimeError, match="search failed"):
        await qdrant_client.search(SearchRequest(text_embedding=[0.1] * 1024, limit=5))

    error_counter.add.assert_called_once_with(1, {"operation": "search_single_vector"})

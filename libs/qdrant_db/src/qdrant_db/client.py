"""Qdrant client implementation with strict request/response contracts.

This module provides a typed wrapper around :class:`qdrant_client.AsyncQdrantClient`
for collection initialization, vector/payload updates, and search operations.
All write and search entry points use explicit contract models and domain errors.
"""

import logging
import time
from typing import Any, Protocol, cast

from common.config import QdrantConfig
from common.utils.request_batcher import RequestBatcher
from pydantic import PositiveInt, SkipValidation, validate_call
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import (
    Filter,
    PointStruct,
    Prefetch,
    QueryRequest,
    SparseVector,
)
from qdrant_db.collection.manager import QdrantCollectionManager
from qdrant_db.errors import (
    PermanentQdrantError,
    ValidationError,
)
from qdrant_db.normalizer import VectorNormalizer
from qdrant_db.qdrant_models import (
    BatchOperationSummary,
    BatchPayloadUpdate,
    BatchVectorUpdate,
    DeduplicationPolicy,
    PayloadUpdateMode,
    SearchFilterCondition,
    SearchRequest,
)
from qdrant_db.query_builder import (
    build_filter,
    build_fusion_query,
    build_prefetch_queries,
    build_search_hits,
    build_text_search_params,
    collect_active_embeddings,
)
from qdrant_db.tracing import emit_telemetry, qdrant_span
from qdrant_db.utils import retry_with_backoff
from qdrant_db.write_builder import (
    build_payload_operations,
    deduplicate_updates,
    group_vector_updates,
    is_transient_qdrant_error,
    normalize_document_vectors,
)
from vector_db_interface import SearchHit, VectorDBClient, VectorDocument

logger = logging.getLogger(__name__)


class _Telemetry(Protocol):
    DB_QUERY_DURATION: Any
    DB_ERRORS: Any


class QdrantClient(VectorDBClient):
    """Qdrant client wrapper with strict request/response contracts."""

    def __init__(
        self,
        config: QdrantConfig,
        async_qdrant_client: AsyncQdrantClient,
        url: str | None = None,
        collection_name: str | None = None,
        telemetry: _Telemetry | None = None,
    ):
        """Initialize a strict-contract Qdrant client instance.

        Args:
            config: Runtime Qdrant settings.
            async_qdrant_client: Initialized async Qdrant transport client.
            url: Optional override for Qdrant URL.
            collection_name: Optional override for collection name.
            telemetry: Optional telemetry registry for recording metrics.
        """
        self.config = config
        self.url = url or config.qdrant_url
        self._collection_name = collection_name or config.qdrant_collection_name
        self._async_client = async_qdrant_client
        self._telemetry = telemetry
        self._distance_metric = config.qdrant_distance_metric

        self._text_vector_name = config.primary_text_vector_name
        self._image_vector_name = config.primary_image_vector_name
        self._sparse_vector_names = set(config.sparse_vector_names)
        self._primary_sparse_vector_name = config.primary_sparse_vector_name
        self._prefetch_limit_multiplier = config.prefetch_limit_multiplier
        self._text_search_params = build_text_search_params(
            hnsw_ef=config.qdrant_search_hnsw_ef,
            rescore=config.qdrant_search_rescore,
            oversampling=config.qdrant_search_oversampling,
        )
        self._rrf_k = config.rrf_k

        self._vector_size = config.vector_names[self._text_vector_name]
        self._image_vector_size = config.vector_names[self._image_vector_name]

        self._normalizer = VectorNormalizer(
            sparse_vector_names=self._sparse_vector_names,
            multivector_vectors=set(config.multivector_vectors),
            vector_names=config.vector_names,
            vector_datatype=config.qdrant_vector_datatype,
        )
        self._collection_manager = QdrantCollectionManager(
            config=config,
            async_client=async_qdrant_client,
            collection_name=self._collection_name,
        )
        self._query_batcher: RequestBatcher[QueryRequest, list[SearchHit]] | None = None
        if config.qdrant_query_batch_max_size > 1:
            self._query_batcher = RequestBatcher(
                self._query_batch,
                max_batch_size=config.qdrant_query_batch_max_size,
                max_wait_seconds=config.qdrant_query_batch_max_wait_ms / 1000,
                concurrency=config.qdrant_query_batch_concurrency,
                name="qdrant_query",
            )

    @property
    def collection_name(self) -> str:
        """Return the configured collection name."""
        return self._collection_name

    @property
    def vector_size(self) -> int:
        """Return the primary text vector size."""
        return self._vector_size

    @property
    def indexed_fields(self) -> frozenset[str]:
        """Return the set of payload field names that have a Qdrant index."""
        return frozenset(self.config.qdrant_indexed_payload_fields.keys())

    @property
    def image_vector_size(self) -> int:
        """Return the primary image vector size."""
        return self._image_vector_size

    @property
    def distance_metric(self) -> str:
        """Return the configured distance metric."""
        return self._distance_metric

    @property
    def connection_url(self) -> str:
        """Return the Qdrant connection URL."""
        return self.url

    @property
    def text_vector_name(self) -> str:
        """Return the configured primary text vector name."""
        return self._text_vector_name

    @property
    def image_vector_name(self) -> str:
        """Return the configured primary image vector name."""
        return self._image_vector_name

    @property
    def sparse_vector_name(self) -> str:
        """Return the configured primary sparse vector name."""
        return self._primary_sparse_vector_name

    @classmethod
    async def create(
        cls,
        config: QdrantConfig,
        async_qdrant_client: AsyncQdrantClient,
        url: str | None = None,
        collection_name: str | None = None,
        telemetry: _Telemetry | None = None,
    ) -> QdrantClient:
        """Create a client and ensure collection state is initialized.

        Args:
            config: Runtime Qdrant settings.
            async_qdrant_client: Initialized async Qdrant transport client.
            url: Optional override for Qdrant URL.
            collection_name: Optional override for collection name.
            telemetry: Optional telemetry registry for recording metrics.

        Returns:
            Initialized :class:`QdrantClient`.
        """
        client = cls(config, async_qdrant_client, url, collection_name, telemetry)
        await client._collection_manager.initialize_collection()
        return client

    async def health_check(self) -> bool:
        """Check that Qdrant responds and holds the collection.

        Returns:
            ``True`` when Qdrant responds and the collection exists, else ``False``.
        """
        is_healthy = await self.collection_exists()
        if not is_healthy:
            logger.error(
                f"Health check failed: collection {self.collection_name!r} is missing "
                "or Qdrant does not answer"
            )
        return is_healthy

    async def get_stats(self) -> dict[str, Any]:
        """Return full collection statistics and schema.

        Merges the complete Qdrant ``CollectionInfo`` response with local
        config fields not present in the SDK response. The result includes
        all nested config (HNSW, optimizer, WAL, quantization, payload schema,
        vector and sparse vector definitions) alongside operational counts.
        ``total_documents`` is approximate, because an exact count visits every
        point.

        Returns:
            Dictionary with all ``CollectionInfo`` fields plus
            ``collection_name``, ``total_documents``, ``vector_size``, and
            ``distance_metric``.

        Raises:
            PermanentQdrantError: If stats retrieval fails.
        """
        try:
            with qdrant_span("get_collection", self.collection_name):
                collection_info = await self._async_client.get_collection(
                    self.collection_name
                )
            with qdrant_span("count", self.collection_name):
                count_result = await self._async_client.count(
                    collection_name=self.collection_name,
                    count_filter=None,
                    exact=False,
                )
            stats = collection_info.model_dump(mode="json")
            stats.update(
                {
                    "collection_name": self.collection_name,
                    "total_documents": count_result.count,
                    "vector_size": self._vector_size,
                    "distance_metric": self._distance_metric,
                }
            )
            return stats
        except Exception as error:
            logger.exception("Failed to get stats")
            raise PermanentQdrantError("Failed to retrieve collection stats") from error

    async def scroll(
        self,
        limit: int = 10,
        with_vectors: bool = False,
        offset: Any | None = None,
        scroll_filter: list[SearchFilterCondition] | None = None,
    ) -> tuple[list[Any], Any | None]:
        """Scroll points from collection.

        Args:
            limit: Max number of points to return.
            with_vectors: Include vector payloads when ``True``.
            offset: Scroll cursor from previous call.
            scroll_filter: Optional filter conditions to narrow results.

        Returns:
            Tuple of points list and next offset cursor.
        """
        with qdrant_span("scroll", self.collection_name):
            return await self._async_client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                with_vectors=with_vectors,
                offset=offset,
                scroll_filter=build_filter(scroll_filter) if scroll_filter else None,
            )

    @validate_call
    async def add_documents(
        self,
        documents: SkipValidation[list[VectorDocument]],
        batch_size: PositiveInt = 100,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> BatchOperationSummary:
        """Upsert documents in batches with per-batch retry.

        Each batch is retried independently on transient failures. A later batch
        failure does not roll back earlier successful batches. Replaying a failed
        call is safe only when overwriting current point values is acceptable,
        because replay may overwrite updates written concurrently by another
        writer.

        Args:
            documents: Documents with vectors and payloads to upsert.
            batch_size: Number of points per upsert request.
            max_retries: Retry attempts per batch for transient failures.
            retry_delay: Longest wait before the first retry, in seconds.

        Returns:
            Batch operation summary.

        Raises:
            pydantic.ValidationError: If ``batch_size`` is less than 1.
            PermanentQdrantError: If any batch fails after all retries.
        """
        if not documents:
            return BatchOperationSummary(total=0, successful=0, failed=0)

        for start in range(0, len(documents), batch_size):
            batch_points = [
                PointStruct(
                    id=doc.id,
                    vector=cast(
                        dict[str, Any],
                        normalize_document_vectors(self._normalizer, doc.vectors),
                    ),
                    payload=doc.payload,
                )
                for doc in documents[start : start + batch_size]
            ]

            async def _upsert(pts: list[PointStruct] = batch_points) -> None:
                with qdrant_span("upsert", self.collection_name):
                    await self._async_client.upsert(
                        collection_name=self.collection_name,
                        points=pts,
                        wait=True,
                    )

            await self._run_retried_operation(
                _upsert, "Failed to upsert documents", max_retries, retry_delay
            )

        return BatchOperationSummary(
            total=len(documents),
            successful=len(documents),
            failed=0,
        )

    async def update_vectors(  # ty: ignore[invalid-method-override]
        self,
        updates: list[BatchVectorUpdate],
        dedup_policy: DeduplicationPolicy = "last-wins",
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> BatchOperationSummary:
        """Batch update point vectors with deduplication and retries.

        Args:
            updates: Requested vector updates.
            dedup_policy: Duplicate handling strategy.
            max_retries: Retry attempts for transient failures.
            retry_delay: Longest wait before the first retry, in seconds.

        Returns:
            Batch operation summary.

        Raises:
            DuplicateUpdateError: If duplicates exist under ``fail`` policy.
            ValidationError: If any update payload is invalid.
            PermanentQdrantError: If Qdrant update fails.
        """
        if not updates:
            return BatchOperationSummary(total=0, successful=0, failed=0)

        deduplicated_updates, duplicates_removed = deduplicate_updates(
            updates=updates,
            key_fn=lambda item: (item.point_id, item.vector_name),
            dedup_policy=dedup_policy,
            duplicate_message=lambda key: (
                f"Duplicate update found for ({key[0]}, {key[1]})"
            ),
        )
        point_updates = group_vector_updates(self._normalizer, deduplicated_updates)

        async def _perform_update() -> None:
            with qdrant_span("update_vectors", self.collection_name):
                await self._async_client.update_vectors(
                    collection_name=self.collection_name,
                    points=point_updates,
                    wait=True,
                )

        await self._run_retried_operation(
            _perform_update,
            "Failed to batch update vectors",
            max_retries,
            retry_delay,
        )

        total = len(deduplicated_updates)
        return BatchOperationSummary(
            total=total,
            successful=total,
            failed=0,
            duplicates_removed=duplicates_removed,
        )

    @validate_call
    async def update_payload(  # ty: ignore[invalid-method-override]
        self,
        updates: list[BatchPayloadUpdate],
        mode: PayloadUpdateMode = "merge",
        dedup_policy: DeduplicationPolicy = "last-wins",
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> BatchOperationSummary:
        """Batch update payload fields for points.

        Args:
            updates: Payload update items.
            mode: ``merge`` or ``overwrite`` update mode.
            dedup_policy: Duplicate handling strategy.
            max_retries: Retry attempts for transient failures.
            retry_delay: Longest wait before the first retry, in seconds.

        Returns:
            Batch operation summary.

        Raises:
            pydantic.ValidationError: If ``mode`` or ``dedup_policy`` is invalid.
            DuplicateUpdateError: If duplicates exist under ``fail`` policy.
            PermanentQdrantError: If Qdrant batch update fails.
        """
        if not updates:
            return BatchOperationSummary(total=0, successful=0, failed=0)

        deduplicated_updates, duplicates_removed = deduplicate_updates(
            updates=updates,
            key_fn=(
                (lambda item: (item.point_id, item.key))
                if mode == "merge"
                else (lambda item: item.point_id)
            ),
            dedup_policy=dedup_policy,
            duplicate_message=lambda key: (
                f"Duplicate payload update found for key={key}"
            ),
        )
        operations = build_payload_operations(deduplicated_updates, mode)

        async def _perform_update() -> None:
            with qdrant_span("batch_update_points", self.collection_name):
                await self._async_client.batch_update_points(
                    collection_name=self.collection_name,
                    update_operations=operations,
                    wait=True,
                )

        await self._run_retried_operation(
            _perform_update,
            "Failed to batch update payload",
            max_retries,
            retry_delay,
        )

        total = len(deduplicated_updates)
        return BatchOperationSummary(
            total=total,
            successful=total,
            failed=0,
            duplicates_removed=duplicates_removed,
        )

    async def get_by_id(
        self,
        point_id: str,
        with_vectors: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch a single point by ID, returning id, payload, and optionally vectors.

        Args:
            point_id: Point identifier.
            with_vectors: When ``True``, include vectors in the response.

        Returns:
            Dictionary with ``id``, ``payload``, and (if requested) ``vector``
            when found, else ``None``.
        """
        with qdrant_span("retrieve", self.collection_name):
            points = await self._async_client.retrieve(
                collection_name=self.collection_name,
                ids=[point_id],
                with_payload=True,
                with_vectors=with_vectors,
            )
        if not points:
            return None
        point = points[0]
        point_record: dict[str, Any] = {
            "id": str(point.id),
            "payload": dict(point.payload) if point.payload else {},
        }
        if with_vectors:
            point_record["vector"] = point.vector
        return point_record

    async def search(self, request: SearchRequest) -> list[SearchHit]:
        """Execute strict-contract search request.

        Args:
            request: Typed search request model.

        Returns:
            List of normalized search hits with vector similarity scores.

        Raises:
            ValidationError: If request implies invalid fusion combination.
        """
        qdrant_filter = build_filter(request.filters, entity_type=request.entity_type)
        active_embeddings = collect_active_embeddings(
            request=request,
            text_vector_name=self._text_vector_name,
            image_vector_name=self._image_vector_name,
            sparse_vector_name=self._primary_sparse_vector_name,
        )

        if len(active_embeddings) == 1 and not request.expanded_text_embeddings:
            vector_name, vector_data = active_embeddings[0]
            return await self._search_single_vector(
                vector_name=vector_name,
                vector_data=vector_data,
                limit=request.limit,
                filters=qdrant_filter,
                score_threshold=request.score_threshold,
                with_payload=request.with_payload,
            )

        sparse_query = next(
            (
                vector_data
                for vector_name, vector_data in active_embeddings
                if vector_name == self._primary_sparse_vector_name
                and isinstance(vector_data, SparseVector)
            ),
            None,
        )
        prefetch_queries = build_prefetch_queries(
            request=request,
            text_vector_name=self._text_vector_name,
            image_vector_name=self._image_vector_name,
            sparse_vector_name=self._primary_sparse_vector_name,
            qdrant_filter=qdrant_filter,
            prefetch_limit=request.limit * self._prefetch_limit_multiplier,
            text_search_params=self._text_search_params,
            sparse_query=sparse_query,
        )
        if len(prefetch_queries) < 2:
            raise ValidationError(
                "Fusion search requires at least two embeddings from text/image/sparse"
            )

        return await self._search_fusion(
            prefetch_queries=prefetch_queries,
            limit=request.limit,
            fusion_method=request.fusion_method,
            score_threshold=request.score_threshold,
            with_payload=request.with_payload,
        )

    async def clear_index(self) -> bool:
        """Delete and recreate the collection.

        Returns:
            ``True`` when both delete and create succeed.
        """
        return await self._collection_manager.clear_index()

    async def delete_collection(self) -> bool:
        """Delete the collection.

        Returns:
            ``True`` when deletion succeeds, else ``False``.
        """
        return await self._collection_manager.delete_collection()

    async def collection_exists(self) -> bool:
        """Check whether the configured collection exists.

        Returns:
            ``True`` when the configured collection is present.
        """
        return await self._collection_manager.collection_exists()

    async def create_collection(self) -> bool:
        """Ensure the collection exists and is compatible.

        Returns:
            ``True`` when collection initialization succeeds.
        """
        return await self._collection_manager.create_collection()

    async def setup_payload_indexes(self) -> None:
        """Create configured payload indexes for filterable metadata fields."""
        await self._collection_manager.setup_payload_indexes()

    async def close(self) -> None:
        """Stop the query batcher when query batching is enabled."""
        if self._query_batcher is not None:
            await self._query_batcher.close()

    async def _run_retried_operation(
        self,
        operation: Any,
        error_message: str,
        max_retries: int,
        retry_delay: float,
    ) -> None:
        """Execute an async Qdrant write operation with transient-error retries.

        Args:
            operation: Zero-argument async callable performing the Qdrant call.
            error_message: Message used when wrapping non-recoverable failures.
            max_retries: Retry attempts for transient failures.
            retry_delay: Longest wait before the first retry, in seconds.

        Raises:
            PermanentQdrantError: If retries are exhausted or a permanent error occurs.
        """
        try:
            await retry_with_backoff(
                operation=operation,
                is_transient_error=is_transient_qdrant_error,
                max_retries=max_retries,
                retry_delay=retry_delay,
            )
        except Exception as error:
            raise PermanentQdrantError(error_message) from error

    async def _execute_timed_query(
        self, operation_name: str, query_request: QueryRequest
    ) -> list[SearchHit]:
        """Run a Qdrant query while recording duration and error telemetry.

        Args:
            operation_name: Telemetry operation label.
            query_request: Prepared Qdrant query request.

        Returns:
            List of normalized search hits.
        """
        start_time = time.perf_counter()
        try:
            hits = await self._run_query(query_request)
            if self._telemetry:
                elapsed = time.perf_counter() - start_time
                telemetry = self._telemetry
                emit_telemetry(
                    lambda: telemetry.DB_QUERY_DURATION.record(
                        elapsed, {"operation": operation_name}
                    ),
                    f"{operation_name}.duration",
                )
        except Exception:
            if self._telemetry:
                telemetry = self._telemetry
                emit_telemetry(
                    lambda: telemetry.DB_ERRORS.add(1, {"operation": operation_name}),
                    f"{operation_name}.error",
                )
            raise
        return hits

    async def _search_single_vector(
        self,
        vector_name: str,
        vector_data: list[float] | SparseVector,
        limit: int,
        filters: Filter | None,
        score_threshold: float | None = None,
        with_payload: bool = True,
    ) -> list[SearchHit]:
        """Run a single-vector query and normalize hits.

        Args:
            vector_name: Named vector field for search.
            vector_data: Query vector values.
            limit: Max hit count.
            filters: Optional Qdrant filter.
            score_threshold: Optional minimum score cutoff applied server-side.
            with_payload: Return each hit's payload.

        Returns:
            List of normalized search hits.
        """
        return await self._execute_timed_query(
            "search_single_vector",
            QueryRequest(
                query=vector_data,
                using=vector_name,
                params=(
                    self._text_search_params
                    if vector_name == self._text_vector_name
                    else None
                ),
                limit=limit,
                with_payload=with_payload,
                with_vector=False,
                filter=filters,
                score_threshold=score_threshold,
            ),
        )

    async def _search_fusion(
        self,
        prefetch_queries: list[Prefetch],
        limit: int,
        fusion_method: str,
        score_threshold: float | None = None,
        with_payload: bool = True,
    ) -> list[SearchHit]:
        """Run fused multi-query search using Query API prefetch and fusion.

        Args:
            prefetch_queries: Prepared prefetch branches for each query signal.
            limit: Max hit count.
            fusion_method: Fusion mode (``rrf`` or ``dbsf``).
            score_threshold: Optional minimum score cutoff applied server-side.
            with_payload: Return each hit's payload.

        Returns:
            List of normalized search hits.
        """
        return await self._execute_timed_query(
            "search_fusion",
            QueryRequest(
                prefetch=prefetch_queries,
                query=build_fusion_query(fusion_method, self._rrf_k),
                limit=limit,
                with_payload=with_payload,
                with_vector=False,
                score_threshold=score_threshold,
            ),
        )

    async def _run_query(self, request: QueryRequest) -> list[SearchHit]:
        """Send one query, through the batcher when query batching is on.

        Args:
            request: Prepared Qdrant query request.

        Returns:
            List of normalized search hits.
        """
        if self._query_batcher is not None:
            return await self._query_batcher.submit(request)
        with qdrant_span("query_points", self.collection_name):
            response = await self._async_client.query_points(
                collection_name=self.collection_name,
                prefetch=request.prefetch,
                query=request.query,
                using=request.using,
                query_filter=request.filter,
                search_params=request.params,
                limit=request.limit if request.limit is not None else 10,
                with_payload=(
                    request.with_payload if request.with_payload is not None else True
                ),
                with_vectors=False,
                score_threshold=request.score_threshold,
            )
        return build_search_hits(response)

    async def _query_batch(self, requests: list[QueryRequest]) -> list[list[SearchHit]]:
        """Send concurrent searches in one ``query_batch_points`` call.

        Args:
            requests: Batch of prepared Qdrant query requests.

        Returns:
            List of normalized search hit lists aligned with ``requests``.
        """
        with qdrant_span("query_batch_points", self.collection_name) as span:
            if len(requests) > 1:
                span.set_attribute("db.operation.batch.size", len(requests))
            responses = await self._async_client.query_batch_points(
                collection_name=self.collection_name, requests=requests
            )
        return [build_search_hits(response) for response in responses]

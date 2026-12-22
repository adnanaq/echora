from __future__ import annotations

import os
from collections.abc import AsyncGenerator

import grpc
import pytest
import pytest_asyncio
from common.utils.id_generation import generate_entity_id
from enrichment_proto.v1 import enrichment_service_pb2_grpc
from enrichment_proto.v1.enrichment_service_pb2 import (
    FetchPageRequest,
    HealthRequest,
    MergeAnimeRequest,
    MergeCharacterRequest,
)
from shared_proto.v1 import anime_pb2
from shared_proto.v1.merge_pb2 import PageKey, StoredPage

pytestmark = pytest.mark.integration

_FIVE_CHARACTERS_PER_PROVIDER: list[tuple[str, list[str]]] = [
    ("anilist", ["40", "17", "11", "1", "246"]),
    ("kitsu", ["1301", "1", "2", "3", "4"]),
    ("mal", ["40", "17", "11", "1", "246"]),
    ("anidb", ["474", "1", "2", "3", "4"]),
    (
        "anime_planet",
        [
            "monkey-d-luffy",
            "naruto-uzumaki",
            "edward-elric",
            "spike-spiegel",
            "son-goku",
        ],
    ),
    ("anisearch", ["311", "1", "2", "3", "4"]),
]


@pytest_asyncio.fixture
async def enrichment_stub() -> AsyncGenerator[
    enrichment_service_pb2_grpc.EnrichmentServiceStub
]:
    target = os.getenv("ENRICHMENT_SERVICE_ADDR", "localhost:8002")
    async with grpc.aio.insecure_channel(target) as channel:
        yield enrichment_service_pb2_grpc.EnrichmentServiceStub(channel)


async def _fetch_live_page(
    enrichment_stub: enrichment_service_pb2_grpc.EnrichmentServiceStub,
    page_key: PageKey,
) -> StoredPage:
    fetched = await enrichment_stub.FetchPage(
        FetchPageRequest(page_key=page_key), timeout=60
    )
    assert not fetched.page.is_not_found, f"{page_key.provider}:{page_key.address}"
    assert not fetched.page.is_dead, f"{page_key.provider}:{page_key.address}"
    return fetched.page


@pytest.mark.asyncio
async def test_health_running_service_reports_healthy_and_names_service(
    enrichment_stub: enrichment_service_pb2_grpc.EnrichmentServiceStub,
) -> None:
    health = await enrichment_stub.Health(HealthRequest())

    assert health.healthy is True
    assert health.service


@pytest.mark.asyncio
async def test_fetch_page_unknown_provider_returns_invalid_argument(
    enrichment_stub: enrichment_service_pb2_grpc.EnrichmentServiceStub,
) -> None:
    with pytest.raises(grpc.aio.AioRpcError) as fetch_error:
        await enrichment_stub.FetchPage(
            FetchPageRequest(
                page_key=PageKey(
                    provider="unknown_provider",
                    entity_type=anime_pb2.ENTITY_TYPE_ANIME,
                    address="1",
                )
            )
        )

    assert fetch_error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.asyncio
async def test_fetch_page_and_merge_anime_live_anilist_work_returns_merged_work(
    enrichment_stub: enrichment_service_pb2_grpc.EnrichmentServiceStub,
) -> None:
    page = await _fetch_live_page(
        enrichment_stub,
        PageKey(
            provider="anilist", entity_type=anime_pb2.ENTITY_TYPE_ANIME, address="21"
        ),
    )
    anime_id = generate_entity_id()

    merged = await enrichment_stub.MergeAnime(
        MergeAnimeRequest(anime_id=anime_id, source_pages=[page])
    )

    assert merged.anime.id == anime_id
    assert merged.anime.title
    assert list(merged.anime.sources)
    assert merged.relation_claims


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "addresses"), _FIVE_CHARACTERS_PER_PROVIDER)
async def test_fetch_page_and_merge_character_live_pages_return_named_characters(
    enrichment_stub: enrichment_service_pb2_grpc.EnrichmentServiceStub,
    provider: str,
    addresses: list[str],
) -> None:
    for address in addresses:
        page = await _fetch_live_page(
            enrichment_stub,
            PageKey(
                provider=provider,
                entity_type=anime_pb2.ENTITY_TYPE_CHARACTER,
                address=address,
            ),
        )
        character_id = generate_entity_id()

        merged = await enrichment_stub.MergeCharacter(
            MergeCharacterRequest(character_id=character_id, source_pages=[page])
        )

        assert merged.character.id == character_id
        assert merged.character.name, f"{provider}:{address}"
        assert list(merged.character.sources), f"{provider}:{address}"

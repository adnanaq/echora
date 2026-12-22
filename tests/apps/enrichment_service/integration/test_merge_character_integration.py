from __future__ import annotations

import json
from datetime import UTC, datetime
from unittest.mock import create_autospec

import grpc
import pytest
from common.utils.id_generation import generate_entity_id
from enrichment.pipeline.anime_proto_mapper import to_proto_timestamp
from enrichment_proto.v1 import enrichment_service_pb2_grpc
from enrichment_proto.v1.enrichment_service_pb2 import (
    MergeCharacterRequest,
)
from enrichment_service.routes.adapter import EnrichmentRoutes
from enrichment_service.runtime import EnrichmentRuntime
from shared_proto.v1 import anime_pb2
from shared_proto.v1.merge_pb2 import PageKey, PageResponse, StoredPage

pytestmark = pytest.mark.integration


@pytest.mark.asyncio
async def test_merge_character_anilist_page_returns_merged_character() -> None:
    server = grpc.aio.server()
    enrichment_service_pb2_grpc.add_EnrichmentServiceServicer_to_server(
        EnrichmentRoutes(runtime=create_autospec(EnrichmentRuntime, instance=True)),
        server,
    )
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()

    now_ts = to_proto_timestamp(datetime.now(UTC))
    page = StoredPage(
        page_key=PageKey(
            provider="anilist",
            entity_type=anime_pb2.ENTITY_TYPE_CHARACTER,
            address="999999040",
        ),
        fetched_at=now_ts,
        responses=[
            PageResponse(
                request_name="main",
                content_type="application/json",
                body=json.dumps(
                    {
                        "data": {
                            "Character": {
                                "id": 40,
                                "name": {
                                    "full": "Monkey D. Luffy",
                                    "native": "モンキー・D・ルフィ",
                                },
                                "description": "Captain of the Straw Hat Pirates.",
                                "siteUrl": "https://anilist.co/character/40",
                                "media": {
                                    "pageInfo": {"hasNextPage": False},
                                    "edges": [
                                        {
                                            "characterRole": "MAIN",
                                            "node": {
                                                "id": 21,
                                                "type": "ANIME",
                                                "title": {"romaji": "One Piece"},
                                            },
                                        }
                                    ],
                                },
                            }
                        }
                    }
                ).encode("utf-8"),
            )
        ],
    )
    try:
        async with (
            grpc.aio.insecure_channel(f"127.0.0.1:{port}") as enrichment_channel,
        ):
            enrichment_stub = enrichment_service_pb2_grpc.EnrichmentServiceStub(
                enrichment_channel
            )

            char_id = generate_entity_id()
            merged = await enrichment_stub.MergeCharacter(
                MergeCharacterRequest(character_id=char_id, source_pages=[page])
            )
            assert merged.character.id == char_id
            assert merged.character.name == "Monkey D. Luffy"
            assert not merged.character.HasField("description")
            assert merged.character.animeography[0].title == "One Piece"
            assert (
                merged.character.animeography[0].role == anime_pb2.CHARACTER_ROLE_MAIN
            )
    finally:
        await server.stop(grace=0)

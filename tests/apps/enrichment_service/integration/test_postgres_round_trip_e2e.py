"""Full end-to-end tests across EnrichmentService, PostgresService, and PostgreSQL."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime, timedelta

import grpc
import pytest
from common.utils.id_generation import generate_entity_id
from enrichment.pipeline.anime_proto_mapper import to_proto_timestamp
from enrichment_proto.v1 import enrichment_service_pb2_grpc
from enrichment_proto.v1.enrichment_service_pb2 import (
    FetchPageRequest,
    HealthRequest,
    MergeAnimeRequest,
    MergeCharacterRequest,
    MergeEpisodeRequest,
)
from google.protobuf.wrappers_pb2 import StringValue  # ty: ignore[unresolved-import]
from postgres_proto.v1 import postgres_service_pb2_grpc
from postgres_proto.v1.postgres_service_pb2 import (
    GetAnimeRequest,
    GetCharacterRequest,
    GetEpisodeRequest,
    ListEpisodesRequest,
    LoadAnimeRequest,
    LoadCharacterRequest,
    LoadEpisodeRequest,
    MarkEpisodeAiredRequest,
    SaveAnimeRequest,
    SaveCharacterRequest,
    SaveEpisodeRequest,
    StorePageRequest,
)
from shared_proto.v1 import anime_pb2
from shared_proto.v1.merge_pb2 import (
    EpisodeListEntry,
    EpisodeReference,
    PageKey,
    PageResponse,
    PageSource,
    StoredPage,
)

pytestmark = pytest.mark.integration

# Prefix of the addresses real provider pages are stored under in these tests, as in
# the other integration tests, so a run never overwrites or collides with real pages.
TEST_ADDRESS_PREFIX = "999999"


def _run_psql(sql: str, variables: dict[str, str] | None = None) -> str:
    """Execute SQL inside the dev PostgreSQL container and return stdout."""
    docker_bin = shutil.which("docker") or "/usr/bin/docker"
    var_flags = "".join(f" -v {key}={val}" for key, val in (variables or {}).items())
    proc = subprocess.run(  # noqa: S603
        [
            docker_bin,
            "exec",
            "-i",
            "echora-dev-postgres",
            "sh",
            "-c",
            'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 -At'
            + var_flags,
        ],
        input=sql,
        text=True,
        capture_output=True,
        check=True,
    )
    return proc.stdout.strip()


async def _store_page_under_test_address(
    postgres_stub: postgres_service_pb2_grpc.PostgresServiceStub,
    fetched_page: StoredPage,
) -> str:
    """Store a fetched page under its test address and return that address.

    The page keeps the provider's real content, so the merge reads real data, while the
    stored page and its links use an address no real page has.

    Args:
        postgres_stub: Client of the PostgreSQL Service.
        fetched_page: Page as FetchPage returned it, under its real address.

    Returns:
        The test address the page is stored under.
    """
    test_page = StoredPage()
    test_page.CopyFrom(fetched_page)
    test_page.page_key.address = f"{TEST_ADDRESS_PREFIX}{fetched_page.page_key.address}"
    await postgres_stub.StorePage(StorePageRequest(page=test_page))
    return test_page.page_key.address


def _delete_test_pages(
    provider_addresses: list[tuple[str, str]], entity_type: str
) -> None:
    """Delete the pages a test stored under its test addresses.

    Args:
        provider_addresses: Provider and test address of each stored page.
        entity_type: Lookup name of the pages' entity type, such as ``anime``.
    """
    for provider, test_address in provider_addresses:
        _run_psql(
            "DELETE FROM provider_page WHERE provider = :'provider' "
            "AND entity_type = :'entity_type' AND address = :'address';",
            {"provider": provider, "entity_type": entity_type, "address": test_address},
        )


@pytest.mark.asyncio
async def test_merge_anime_postgres_full_round_trip_end_to_end() -> None:
    """Verify FetchPage, StorePage, LoadAnime, MergeAnime, SaveAnime, GetAnime, and locking."""
    enrichment_target = os.getenv("ENRICHMENT_SERVICE_ADDR", "localhost:8002")
    postgres_target = os.getenv("POSTGRES_SERVICE_ADDR", "localhost:8004")
    anime_id = generate_entity_id()
    test_address = f"{TEST_ADDRESS_PREFIX}21"

    try:
        async with (
            grpc.aio.insecure_channel(enrichment_target) as enrichment_channel,
            grpc.aio.insecure_channel(postgres_target) as postgres_channel,
        ):
            enrichment_stub = enrichment_service_pb2_grpc.EnrichmentServiceStub(
                enrichment_channel
            )
            postgres_stub = postgres_service_pb2_grpc.PostgresServiceStub(
                postgres_channel
            )

            fetched = await enrichment_stub.FetchPage(
                FetchPageRequest(
                    page_key=PageKey(
                        provider="anilist",
                        entity_type=anime_pb2.ENTITY_TYPE_ANIME,
                        address="21",
                    )
                ),
                timeout=30,
            )
            stored_address = await _store_page_under_test_address(
                postgres_stub, fetched.page
            )
            assert stored_address == test_address

            await asyncio.to_thread(
                _run_psql,
                (
                    "INSERT INTO anime (id) VALUES (:'anime_id');\n"
                    "INSERT INTO anime_source (anime_id, provider, entity_type, address) "
                    "VALUES (:'anime_id', 'anilist', 'anime', :'address');"
                ),
                {"anime_id": anime_id, "address": test_address},
            )

            loaded_1 = await postgres_stub.LoadAnime(
                LoadAnimeRequest(anime_id=anime_id)
            )
            merged_1 = await enrichment_stub.MergeAnime(
                MergeAnimeRequest(
                    anime_id=anime_id,
                    source_pages=loaded_1.source_pages,
                    partial_source_pages=loaded_1.partial_source_pages,
                    corrections=loaded_1.corrections,
                    known_episodes=loaded_1.known_episodes,
                )
            )
            assert merged_1.anime.id == anime_id
            assert merged_1.anime.title

            saved_1 = await postgres_stub.SaveAnime(
                SaveAnimeRequest(
                    anime_id=anime_id,
                    expected_version=loaded_1.version,
                    merge_version=1,
                    anime=merged_1.anime,
                    relation_claims=merged_1.relation_claims,
                    episodes=merged_1.episodes,
                    page_sources=merged_1.page_sources,
                )
            )
            assert saved_1.has_changed is True
            assert saved_1.version == loaded_1.version + 1
            assert [
                (page_source.page_key.provider, page_source.page_key.address)
                for page_source in merged_1.page_sources
            ] == [("anilist", test_address)]

            got_1 = await postgres_stub.GetAnime(GetAnimeRequest(anime_id=anime_id))
            assert got_1.visible_anime.version == saved_1.version
            assert list(got_1.visible_anime.anime.sources) == [
                page_source.source for page_source in merged_1.page_sources
            ]
            assert (
                got_1.visible_anime.anime.type
                == merged_1.anime.type
                != anime_pb2.ANIME_TYPE_UNSPECIFIED
            )
            assert (
                got_1.visible_anime.anime.status
                == merged_1.anime.status
                != anime_pb2.ANIME_STATUS_UNSPECIFIED
            )

            test_atmosphere = f"e2e-atmo-{anime_id}"
            test_mood = f"e2e-mood-{anime_id}"
            await asyncio.to_thread(
                _run_psql,
                (
                    "UPDATE anime SET plot = 'Crew crosses the Grand Line.', "
                    "setting = 'Ocean world of islands.', "
                    "spoilers = 'Luffy awakens Gear 5.' "
                    "WHERE id = :'anime_id';\n"
                    "INSERT INTO atmosphere (name) VALUES (:'atmosphere');\n"
                    "INSERT INTO mood (name) VALUES (:'mood');\n"
                    "INSERT INTO anime_atmosphere (anime_id, atmosphere) "
                    "VALUES (:'anime_id', :'atmosphere');\n"
                    "INSERT INTO anime_mood (anime_id, mood) "
                    "VALUES (:'anime_id', :'mood');"
                ),
                {
                    "anime_id": anime_id,
                    "atmosphere": test_atmosphere,
                    "mood": test_mood,
                },
            )
            got_with_ai_fields = await postgres_stub.GetAnime(
                GetAnimeRequest(anime_id=anime_id)
            )
            assert (
                got_with_ai_fields.visible_anime.anime.plot
                == "Crew crosses the Grand Line."
            )
            assert (
                got_with_ai_fields.visible_anime.anime.setting
                == "Ocean world of islands."
            )
            assert (
                got_with_ai_fields.visible_anime.anime.spoilers
                == "Luffy awakens Gear 5."
            )
            assert list(got_with_ai_fields.visible_anime.anime.atmosphere) == [
                test_atmosphere
            ]
            assert list(got_with_ai_fields.visible_anime.anime.mood) == [test_mood]

            loaded_2 = await postgres_stub.LoadAnime(
                LoadAnimeRequest(anime_id=anime_id)
            )
            merged_2 = await enrichment_stub.MergeAnime(
                MergeAnimeRequest(
                    anime_id=anime_id,
                    source_pages=loaded_2.source_pages,
                    partial_source_pages=loaded_2.partial_source_pages,
                    corrections=loaded_2.corrections,
                    known_episodes=loaded_2.known_episodes,
                )
            )
            saved_2 = await postgres_stub.SaveAnime(
                SaveAnimeRequest(
                    anime_id=anime_id,
                    expected_version=loaded_2.version,
                    merge_version=1,
                    anime=merged_2.anime,
                    relation_claims=merged_2.relation_claims,
                    episodes=merged_2.episodes,
                    page_sources=merged_2.page_sources,
                )
            )
            assert saved_2.has_changed is False
            assert saved_2.version == saved_1.version

            corr_hex = (
                StringValue(value="One Piece (Corrected)").SerializeToString().hex()
            )
            await asyncio.to_thread(
                _run_psql,
                (
                    "INSERT INTO anime_field_correction "
                    "(anime_id, field_name, value_message, value, approved_by) "
                    "VALUES (:'anime_id', 'title', 'google.protobuf.StringValue', "
                    "decode(:'corr_hex', 'hex'), 'integration-test');"
                ),
                {"anime_id": anime_id, "corr_hex": corr_hex},
            )
            loaded_3 = await postgres_stub.LoadAnime(
                LoadAnimeRequest(anime_id=anime_id)
            )
            merged_3 = await enrichment_stub.MergeAnime(
                MergeAnimeRequest(
                    anime_id=anime_id,
                    source_pages=loaded_3.source_pages,
                    partial_source_pages=loaded_3.partial_source_pages,
                    corrections=loaded_3.corrections,
                    known_episodes=loaded_3.known_episodes,
                )
            )
            assert merged_3.anime.title == "One Piece (Corrected)"
            saved_3 = await postgres_stub.SaveAnime(
                SaveAnimeRequest(
                    anime_id=anime_id,
                    expected_version=loaded_3.version,
                    merge_version=1,
                    anime=merged_3.anime,
                    relation_claims=merged_3.relation_claims,
                    episodes=merged_3.episodes,
                    page_sources=merged_3.page_sources,
                )
            )
            assert saved_3.has_changed is True
            assert saved_3.version == saved_2.version + 1

            got_after_save = await postgres_stub.GetAnime(
                GetAnimeRequest(anime_id=anime_id)
            )
            assert (
                got_after_save.visible_anime.anime.plot
                == "Crew crosses the Grand Line."
            )
            assert (
                got_after_save.visible_anime.anime.setting == "Ocean world of islands."
            )
            assert (
                got_after_save.visible_anime.anime.spoilers == "Luffy awakens Gear 5."
            )
            assert list(got_after_save.visible_anime.anime.atmosphere) == [
                test_atmosphere
            ]
            assert list(got_after_save.visible_anime.anime.mood) == [test_mood]

            with pytest.raises(grpc.aio.AioRpcError) as stale_exc:
                await postgres_stub.SaveAnime(
                    SaveAnimeRequest(
                        anime_id=anime_id,
                        expected_version=loaded_3.version,
                        merge_version=1,
                        anime=merged_3.anime,
                    )
                )
            assert stale_exc.value.code() == grpc.StatusCode.ABORTED
    finally:
        await asyncio.to_thread(
            _run_psql,
            (
                "DELETE FROM outbox WHERE entity_id = :'anime_id';\n"
                "DELETE FROM anime WHERE id = :'anime_id';\n"
                "DELETE FROM atmosphere WHERE name = :'atmosphere';\n"
                "DELETE FROM mood WHERE name = :'mood';"
            ),
            {
                "anime_id": anime_id,
                "atmosphere": f"e2e-atmo-{anime_id}",
                "mood": f"e2e-mood-{anime_id}",
            },
        )
        await asyncio.to_thread(
            _delete_test_pages, [("anilist", test_address)], "anime"
        )


@pytest.mark.asyncio
async def test_merge_episode_postgres_full_round_trip_end_to_end() -> None:
    """Verify StorePage, LoadEpisode, MergeEpisode, SaveEpisode, MarkEpisodeAired, and locking."""
    enrichment_target = os.getenv("ENRICHMENT_SERVICE_ADDR", "localhost:8002")
    postgres_target = os.getenv("POSTGRES_SERVICE_ADDR", "localhost:8004")
    anime_id = generate_entity_id()
    episode_id = generate_entity_id()
    ep_address = f"e2e-{episode_id}"
    now_ts = to_proto_timestamp(datetime.now(UTC))
    ep_page = StoredPage(
        page_key=PageKey(
            provider="kitsu",
            entity_type=anime_pb2.ENTITY_TYPE_EPISODE,
            address=ep_address,
        ),
        fetched_at=now_ts,
        responses=[
            PageResponse(
                request_name="main",
                content_type="application/json",
                body=json.dumps(
                    {
                        "data": {
                            "id": ep_address,
                            "type": "episodes",
                            "attributes": {
                                "number": 1,
                                "canonicalTitle": "I'm Luffy!",
                                "synopsis": "Luffy sets out to sea.",
                                "airdate": "1999-10-20",
                                "length": 24,
                            },
                        }
                    }
                ).encode("utf-8"),
            )
        ],
    )

    try:
        async with (
            grpc.aio.insecure_channel(enrichment_target) as enrichment_channel,
            grpc.aio.insecure_channel(postgres_target) as postgres_channel,
        ):
            enrichment_stub = enrichment_service_pb2_grpc.EnrichmentServiceStub(
                enrichment_channel
            )
            postgres_stub = postgres_service_pb2_grpc.PostgresServiceStub(
                postgres_channel
            )

            await postgres_stub.StorePage(StorePageRequest(page=ep_page))
            await asyncio.to_thread(
                _run_psql,
                "INSERT INTO anime (id) VALUES (:'anime_id');",
                {"anime_id": anime_id},
            )
            await postgres_stub.SaveAnime(
                SaveAnimeRequest(
                    anime_id=anime_id,
                    expected_version=1,
                    merge_version=1,
                    anime=anime_pb2.Anime(
                        id=anime_id,
                        title="One Piece",
                        type=anime_pb2.ANIME_TYPE_TV,
                        status=anime_pb2.ANIME_STATUS_ONGOING,
                    ),
                    episodes=[
                        EpisodeReference(
                            episode_id=episode_id,
                            episode_number=1,
                            title="I'm Luffy!",
                            page_sources=[PageSource(page_key=ep_page.page_key)],
                            list_entries=[
                                EpisodeListEntry(
                                    provider="mal",
                                    title="I'm Luffy! List Title",
                                    is_filler=False,
                                )
                            ],
                        )
                    ],
                )
            )

            loaded_1 = await postgres_stub.LoadEpisode(
                LoadEpisodeRequest(episode_id=episode_id)
            )
            assert loaded_1.anime_id == anime_id
            assert len(loaded_1.source_pages) == 1

            merged_1 = await enrichment_stub.MergeEpisode(
                MergeEpisodeRequest(
                    episode_id=episode_id,
                    anime_id=loaded_1.anime_id,
                    episode_number=loaded_1.episode_number,
                    source_pages=loaded_1.source_pages,
                    corrections=loaded_1.corrections,
                    list_entries=loaded_1.list_entries,
                )
            )
            assert merged_1.episode.id == episode_id
            assert merged_1.episode.title == "I'm Luffy! List Title"

            saved_1 = await postgres_stub.SaveEpisode(
                SaveEpisodeRequest(
                    episode_id=episode_id,
                    expected_version=loaded_1.version,
                    merge_version=1,
                    episode=merged_1.episode,
                )
            )
            assert saved_1.has_changed is True
            assert saved_1.version == loaded_1.version + 1

            await asyncio.to_thread(
                _run_psql,
                "UPDATE episode SET spoilers = 'Luffy punches Alvida.' WHERE id = :'episode_id';",
                {"episode_id": episode_id},
            )
            got_episode = await postgres_stub.GetEpisode(
                GetEpisodeRequest(episode_id=episode_id)
            )
            assert (
                got_episode.visible_episode.episode.spoilers == "Luffy punches Alvida."
            )
            listed_episodes = await postgres_stub.ListEpisodes(
                ListEpisodesRequest(anime_id=anime_id)
            )
            assert len(listed_episodes.episodes) == 1
            assert (
                listed_episodes.episodes[0].episode.spoilers == "Luffy punches Alvida."
            )

            loaded_2 = await postgres_stub.LoadEpisode(
                LoadEpisodeRequest(episode_id=episode_id)
            )
            merged_2 = await enrichment_stub.MergeEpisode(
                MergeEpisodeRequest(
                    episode_id=episode_id,
                    anime_id=loaded_2.anime_id,
                    episode_number=loaded_2.episode_number,
                    source_pages=loaded_2.source_pages,
                    corrections=loaded_2.corrections,
                    list_entries=loaded_2.list_entries,
                )
            )
            saved_2 = await postgres_stub.SaveEpisode(
                SaveEpisodeRequest(
                    episode_id=episode_id,
                    expected_version=loaded_2.version,
                    merge_version=1,
                    episode=merged_2.episode,
                )
            )
            assert saved_2.has_changed is False
            assert saved_2.version == saved_1.version

            aired_1 = await postgres_stub.MarkEpisodeAired(
                MarkEpisodeAiredRequest(episode_id=episode_id)
            )
            aired_2 = await postgres_stub.MarkEpisodeAired(
                MarkEpisodeAiredRequest(episode_id=episode_id)
            )
            assert aired_1.has_notified is True
            assert aired_2.has_notified is False

            corr_hex = (
                StringValue(value="I'm Luffy (Corrected)").SerializeToString().hex()
            )
            await asyncio.to_thread(
                _run_psql,
                (
                    "INSERT INTO episode_field_correction "
                    "(episode_id, field_name, value_message, value, approved_by) "
                    "VALUES (:'episode_id', 'title', 'google.protobuf.StringValue', "
                    "decode(:'corr_hex', 'hex'), 'integration-test');"
                ),
                {"episode_id": episode_id, "corr_hex": corr_hex},
            )
            loaded_3 = await postgres_stub.LoadEpisode(
                LoadEpisodeRequest(episode_id=episode_id)
            )
            merged_3 = await enrichment_stub.MergeEpisode(
                MergeEpisodeRequest(
                    episode_id=episode_id,
                    anime_id=loaded_3.anime_id,
                    episode_number=loaded_3.episode_number,
                    source_pages=loaded_3.source_pages,
                    corrections=loaded_3.corrections,
                    list_entries=loaded_3.list_entries,
                )
            )
            assert merged_3.episode.title == "I'm Luffy (Corrected)"
            saved_3 = await postgres_stub.SaveEpisode(
                SaveEpisodeRequest(
                    episode_id=episode_id,
                    expected_version=loaded_3.version,
                    merge_version=1,
                    episode=merged_3.episode,
                )
            )
            assert saved_3.has_changed is True
            assert saved_3.version == saved_2.version + 1

            got_episode_after_save = await postgres_stub.GetEpisode(
                GetEpisodeRequest(episode_id=episode_id)
            )
            assert (
                got_episode_after_save.visible_episode.episode.spoilers
                == "Luffy punches Alvida."
            )

            with pytest.raises(grpc.aio.AioRpcError) as stale_exc:
                await postgres_stub.SaveEpisode(
                    SaveEpisodeRequest(
                        episode_id=episode_id,
                        expected_version=loaded_3.version,
                        merge_version=1,
                        episode=merged_3.episode,
                    )
                )
            assert stale_exc.value.code() == grpc.StatusCode.ABORTED
    finally:
        await asyncio.to_thread(
            _run_psql,
            (
                "DELETE FROM outbox WHERE entity_id IN (:'anime_id', :'episode_id');\n"
                "DELETE FROM episode WHERE id = :'episode_id';\n"
                "DELETE FROM anime WHERE id = :'anime_id';\n"
                "DELETE FROM provider_page WHERE provider = 'kitsu' AND entity_type = 'episode' AND address = :'ep_address';"
            ),
            {
                "anime_id": anime_id,
                "episode_id": episode_id,
                "ep_address": ep_address,
            },
        )


@pytest.mark.asyncio
async def test_merge_character_postgres_full_scenarios_end_to_end() -> None:
    """Verify multi-provider merge, corrections, outbox, locking, and error statuses."""
    enrichment_target = os.getenv("ENRICHMENT_SERVICE_ADDR", "localhost:8002")
    postgres_target = os.getenv("POSTGRES_SERVICE_ADDR", "localhost:8004")
    char_id = generate_entity_id()
    provider_pages = [
        ("anilist", "1"),
        ("kitsu", "2"),
        ("mal", "1"),
        ("anime_planet", "spike-spiegel"),
    ]
    test_pages = [
        (provider, f"{TEST_ADDRESS_PREFIX}{address}")
        for provider, address in provider_pages
    ]

    try:
        async with (
            grpc.aio.insecure_channel(enrichment_target) as enrichment_channel,
            grpc.aio.insecure_channel(postgres_target) as postgres_channel,
        ):
            enrichment_stub = enrichment_service_pb2_grpc.EnrichmentServiceStub(
                enrichment_channel
            )
            postgres_stub = postgres_service_pb2_grpc.PostgresServiceStub(
                postgres_channel
            )

            for provider, address in provider_pages:
                fetched = await enrichment_stub.FetchPage(
                    FetchPageRequest(
                        page_key=PageKey(
                            provider=provider,
                            entity_type=anime_pb2.ENTITY_TYPE_CHARACTER,
                            address=address,
                        )
                    ),
                    timeout=30,
                )
                await _store_page_under_test_address(postgres_stub, fetched.page)

            await asyncio.to_thread(
                _run_psql,
                "INSERT INTO character (id, name) VALUES (:'char_id', 'Spike Temp');",
                {"char_id": char_id},
            )
            for provider, address in test_pages:
                await asyncio.to_thread(
                    _run_psql,
                    (
                        "INSERT INTO character_source (character_id, provider, entity_type, address) "
                        "VALUES (:'char_id', :'provider', 'character', :'address');"
                    ),
                    {"char_id": char_id, "provider": provider, "address": address},
                )

            loaded = await postgres_stub.LoadCharacter(
                LoadCharacterRequest(character_id=char_id)
            )
            merged = await enrichment_stub.MergeCharacter(
                MergeCharacterRequest(
                    character_id=char_id,
                    source_pages=loaded.source_pages,
                    corrections=loaded.corrections,
                )
            )
            assert merged.character.name == "Spike Spiegel"
            assert len(merged.character.sources) >= 4
            assert len(merged.character.animeography) >= 3

            saved_1 = await postgres_stub.SaveCharacter(
                SaveCharacterRequest(
                    character_id=char_id,
                    expected_version=loaded.version,
                    merge_version=1,
                    character=merged.character,
                )
            )
            assert saved_1.has_changed is True
            assert saved_1.version == 2
            assert "description" not in merged.character.spoiler_attributes

            await asyncio.to_thread(
                _run_psql,
                (
                    "UPDATE character SET spoilers = 'Final duel with Vicious.' "
                    "WHERE id = :'char_id';\n"
                    "INSERT INTO character_spoiler_attribute "
                    "(character_id, spoiler_name, spoiler_value) "
                    "VALUES (:'char_id', 'former_syndicate', 'Red Dragon') "
                    "ON CONFLICT (character_id, spoiler_name) DO UPDATE "
                    "SET spoiler_value = EXCLUDED.spoiler_value;"
                ),
                {"char_id": char_id},
            )
            got_character = await postgres_stub.GetCharacter(
                GetCharacterRequest(character_id=char_id)
            )
            assert (
                got_character.visible_character.character.spoilers
                == "Final duel with Vicious."
            )
            assert (
                got_character.visible_character.character.spoiler_attributes[
                    "former_syndicate"
                ]
                == "Red Dragon"
            )
            assert (
                "description"
                not in got_character.visible_character.character.spoiler_attributes
            )

            outbox_subjects = await asyncio.to_thread(
                _run_psql,
                "SELECT subject FROM outbox WHERE entity_id = :'char_id' ORDER BY created_at;",
                {"char_id": char_id},
            )
            assert "character.created" in outbox_subjects.splitlines()

            correction_hex = (
                StringValue(value="Spike Spiegel (Corrected)").SerializeToString().hex()
            )
            await asyncio.to_thread(
                _run_psql,
                (
                    "INSERT INTO character_field_correction "
                    "(character_id, field_name, value_message, value, approved_by) "
                    "VALUES (:'char_id', 'name', 'google.protobuf.StringValue', "
                    "decode(:'corr_hex', 'hex'), 'integration-test');"
                ),
                {"char_id": char_id, "corr_hex": correction_hex},
            )
            loaded_with_corr = await postgres_stub.LoadCharacter(
                LoadCharacterRequest(character_id=char_id)
            )
            merged_with_corr = await enrichment_stub.MergeCharacter(
                MergeCharacterRequest(
                    character_id=char_id,
                    source_pages=loaded_with_corr.source_pages,
                    corrections=loaded_with_corr.corrections,
                )
            )
            assert merged_with_corr.character.name == "Spike Spiegel (Corrected)"

            saved_2 = await postgres_stub.SaveCharacter(
                SaveCharacterRequest(
                    character_id=char_id,
                    expected_version=loaded_with_corr.version,
                    merge_version=1,
                    character=merged_with_corr.character,
                )
            )
            assert saved_2.has_changed is True
            assert saved_2.version == 3

            got_character_after_save = await postgres_stub.GetCharacter(
                GetCharacterRequest(character_id=char_id)
            )
            assert got_character_after_save.visible_character.character.spoilers == (
                "Final duel with Vicious."
            )

            with pytest.raises(grpc.aio.AioRpcError) as stale_exc:
                await postgres_stub.SaveCharacter(
                    SaveCharacterRequest(
                        character_id=char_id,
                        expected_version=loaded_with_corr.version,
                        merge_version=1,
                        character=merged_with_corr.character,
                    )
                )
            assert stale_exc.value.code() == grpc.StatusCode.ABORTED

            with pytest.raises(grpc.aio.AioRpcError) as missing_exc:
                await postgres_stub.LoadCharacter(
                    LoadCharacterRequest(character_id=generate_entity_id())
                )
            assert missing_exc.value.code() == grpc.StatusCode.NOT_FOUND

            with pytest.raises(grpc.aio.AioRpcError) as invalid_merge_exc:
                await enrichment_stub.MergeCharacter(
                    MergeCharacterRequest(
                        character_id="", source_pages=loaded.source_pages
                    )
                )
            assert invalid_merge_exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    finally:
        await asyncio.to_thread(
            _run_psql,
            (
                "DELETE FROM outbox WHERE entity_id = :'char_id';\n"
                "DELETE FROM character WHERE id = :'char_id';"
            ),
            {"char_id": char_id},
        )
        await asyncio.to_thread(_delete_test_pages, test_pages, "character")


@pytest.mark.asyncio
async def test_enrichment_and_postgres_all_rpc_endpoints_and_errors_e2e() -> None:
    """Exercise Health, StorePage idempotency/update, FetchPage errors, and Load/Mark errors."""
    enrichment_target = os.getenv("ENRICHMENT_SERVICE_ADDR", "localhost:8002")
    postgres_target = os.getenv("POSTGRES_SERVICE_ADDR", "localhost:8004")
    test_addr = str(900_000_000 + int.from_bytes(os.urandom(3), "big"))
    now_dt = datetime.now(UTC)
    page_v1_ts = to_proto_timestamp(now_dt - timedelta(seconds=2))
    page_v2_ts = to_proto_timestamp(now_dt)

    async with (
        grpc.aio.insecure_channel(enrichment_target) as enrichment_channel,
        grpc.aio.insecure_channel(postgres_target) as postgres_channel,
    ):
        enrichment_stub = enrichment_service_pb2_grpc.EnrichmentServiceStub(
            enrichment_channel
        )
        postgres_stub = postgres_service_pb2_grpc.PostgresServiceStub(postgres_channel)

        health_resp = await enrichment_stub.Health(HealthRequest())
        assert health_resp.healthy is True
        assert health_resp.service

        page_v1 = StoredPage(
            page_key=PageKey(
                provider="anilist",
                entity_type=anime_pb2.ENTITY_TYPE_ANIME,
                address=test_addr,
            ),
            fetched_at=page_v1_ts,
            responses=[
                PageResponse(
                    request_name="main",
                    content_type="application/json",
                    body=b'{"v": 1}',
                )
            ],
        )
        page_v2 = StoredPage(
            page_key=page_v1.page_key,
            fetched_at=page_v2_ts,
            responses=[
                PageResponse(
                    request_name="main",
                    content_type="application/json",
                    body=b'{"v": 2}',
                )
            ],
        )
        try:
            stored_1 = await postgres_stub.StorePage(StorePageRequest(page=page_v1))
            stored_repeat = await postgres_stub.StorePage(
                StorePageRequest(page=page_v1)
            )
            stored_updated = await postgres_stub.StorePage(
                StorePageRequest(page=page_v2)
            )
            assert stored_1.has_changed is True
            assert stored_repeat.has_changed is False
            assert stored_updated.has_changed is True

            with pytest.raises(grpc.aio.AioRpcError) as bad_fetch:
                await enrichment_stub.FetchPage(
                    FetchPageRequest(
                        page_key=PageKey(
                            provider="unknown_provider",
                            entity_type=anime_pb2.ENTITY_TYPE_ANIME,
                            address="1",
                        )
                    )
                )
            assert bad_fetch.value.code() == grpc.StatusCode.INVALID_ARGUMENT

            for bad_call in (
                postgres_stub.LoadAnime(LoadAnimeRequest(anime_id="not-a-uuid")),
                postgres_stub.LoadEpisode(LoadEpisodeRequest(episode_id="not-a-uuid")),
                postgres_stub.MarkEpisodeAired(
                    MarkEpisodeAiredRequest(episode_id="not-a-uuid")
                ),
            ):
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await bad_call
                assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

            for missing_call in (
                postgres_stub.LoadAnime(
                    LoadAnimeRequest(anime_id=generate_entity_id())
                ),
                postgres_stub.LoadEpisode(
                    LoadEpisodeRequest(episode_id=generate_entity_id())
                ),
                postgres_stub.MarkEpisodeAired(
                    MarkEpisodeAiredRequest(episode_id=generate_entity_id())
                ),
            ):
                with pytest.raises(grpc.aio.AioRpcError) as exc_info:
                    await missing_call
                assert exc_info.value.code() == grpc.StatusCode.NOT_FOUND
        finally:
            await asyncio.to_thread(
                _run_psql,
                "DELETE FROM provider_page WHERE provider = 'anilist' AND entity_type = 'anime' AND address = :'addr';",
                {"addr": test_addr},
            )

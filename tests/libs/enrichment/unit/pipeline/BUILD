"""Enrichment pipeline unit tests."""

python_sources(
    name="conftest",
    sources=["conftest.py"],
)

python_tests(
    dependencies=[
        ":conftest",
        "//tests/libs/enrichment/unit:conftest",
        "//libs/enrichment/src/enrichment",
        "//libs/http_cache/src/http_cache",
        "//:reqs0#pytest-asyncio",
        "//:reqs0#pytest-mock",
    ],
    overrides={
        "test_anime_merge.py": {
            "dependencies": [
                "//crates/postgres_service:merge_fixtures",
                "//tests/libs/enrichment/unit/sources/anidb:fixtures",
                "//tests/libs/enrichment/unit/sources/anisearch:fixtures",
                "//tests/libs/enrichment/unit/sources/mal:fixtures",
            ],
        },
        "test_episode_merge.py": {
            "dependencies": [
                "//tests/libs/enrichment/unit/sources/mal:fixtures",
            ],
        },
        "test_character_merge.py": {
            "dependencies": [
                "//tests/libs/enrichment/unit/sources/anidb:fixtures",
                "//tests/libs/enrichment/unit/sources/anime_planet:fixtures",
                "//tests/libs/enrichment/unit/sources/anisearch:fixtures",
                "//tests/libs/enrichment/unit/sources/mal:fixtures",
            ],
        },
    },
)

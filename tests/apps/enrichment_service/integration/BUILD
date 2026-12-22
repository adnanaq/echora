python_test_utils(
    name="conftest",
    sources=["conftest.py"],
    dependencies=["//:reqs0#pytest"],
)

python_tests(
    name="integration",
    # These files share the dev Enrichment Service, so they run in one pytest process, one
    # after another. Each test gets a throwaway PostgreSQL Service of its own (conftest.py).
    batch_compatibility_tag="enrichment-service-dev-stack",
    # Pants builds the PostgreSQL Service image from this checkout before the tests run,
    # so the end-to-end tests run the code under test.
    runtime_package_dependencies=["//crates/postgres_service:postgres-service-image"],
    dependencies=[
        "//:reqs0#pytest",
        "//:reqs0#pytest-asyncio",
        "//apps/enrichment_service/src/enrichment_service:enrichment_service",
    ],
    overrides={
        "test_merge_episode_integration.py": {
            "dependencies": [
                "//tests/libs/enrichment/unit/sources/anidb:fixtures",
                "//tests/libs/enrichment/unit/sources/anisearch:fixtures",
                "//tests/libs/enrichment/unit/sources/mal:fixtures",
            ],
        },
    },
)

python_sources(
    name="scripts",
    dependencies=[
        "//libs/common/src/common",
        "//libs/enrichment/src/enrichment",
        "//libs/qdrant_db/src/qdrant_db",
        "//libs/seed_cleaning/src/seed_cleaning",
        "//libs/vector_processing/src/vector_processing",
        "//libs/work_matching/src/work_matching",
        "//:reqs0#grpcio-tools",
    ],
    # The proto scripts take only what they import when run through Pants; CI runs them directly with uv.
    overrides={
        "generate-proto.py": {
            "run_goal_use_sandbox": False,
            "dependencies": ["//:reqs0#grpcio-tools"],
        },
        "check_anime_model_proto_contract.py": {"dependencies": []},
        "reindex_anime_database.py": {"run_goal_use_sandbox": False},
    },
)

pex_binary(
    name="populate_vector_observability",
    entry_point="populate_vector_observability",
    dependencies=[
        ":scripts",
        "//apps/vector_service/src/vector_proto:proto",
        "//libs/common/src/shared_proto:proto",
    ],
)

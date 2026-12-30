python_sources(
    name="scripts",
    dependencies=[
        "//libs/common/src/common",
        "//libs/enrichment/src/enrichment",
        "//libs/qdrant_db/src/qdrant_db",
        "//libs/vector_processing/src/vector_processing",
        "//:reqs0#grpcio-tools",
    ],
    # The proto scripts take only what they import when run through Pants; CI runs them directly with uv.
    overrides={
        "generate-proto.py": {
            "run_goal_use_sandbox": False,
            "dependencies": ["//:reqs0#grpcio-tools"],
        },
        "check_anime_model_proto_contract.py": {"dependencies": []},
        # The schema check reads these files as text, so Pants cannot infer them from imports.
        "check_postgres_schema.py": {
            "dependencies": [
                "//crates/echora_domain:correctable_field",
                "//crates/echora_domain:provider",
                "//crates/postgres_db:anime_relation_type",
                "//crates/postgres_db:migrations",
                "//libs/enrichment/src/enrichment/pipeline/anime_field_corrections.py",
                "//libs/enrichment/src/enrichment/pipeline/relationship_merger.py",
            ],
        },
        "reindex_anime_database.py": {"run_goal_use_sandbox": False},
    },
)

pex_binary(
    name="populate_vector_observability",
    entry_point="populate_vector_observability",
    dependencies=[
        ":scripts",
        "//libs/common/src/vector_proto:proto",
        "//libs/common/src/shared_proto:proto",
    ],
)

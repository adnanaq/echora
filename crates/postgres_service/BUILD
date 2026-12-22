"""PostgreSQL gRPC service Docker image target."""

files(
    name="sources",
    sources=["Cargo.toml", "src/**/*.rs"],
)

# A merge result the Enrichment Service records from saved provider pages, which the
# service's tests save and read back.
resources(
    name="merge_fixtures",
    sources=["tests/fixtures/merged_one_piece.*"],
)

docker_image(
    name="postgres-service-image",
    source="Dockerfile.prd",
    context_root=".",
    dependencies=[
        "//:rust_workspace",
        "//crates/common:sources",
        "//crates/echora_domain:sources",
        "//crates/echora_protos:sources",
        "//crates/event_bus:sources",
        "//crates/postgres_db:sources",
        "//crates/temporal_workflows:sources",
        "//crates/update_service:sources",
        ":sources",
    ],
)

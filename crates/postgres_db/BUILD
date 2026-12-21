"""PostgreSQL database library crate sources for Docker image builds."""

files(
    name="migrations",
    sources=["migrations/**/*.sql"],
)

files(
    name="anime_relation_type",
    sources=["src/anime_relation_type.rs"],
)

files(
    name="sources",
    sources=["Cargo.toml", "build.rs", "src/**/*.rs", "migrations/**/*.sql"],
)

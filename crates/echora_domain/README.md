# `echora_domain`

Domain types that every Echora Rust service shares, so the PostgreSQL Service, the Temporal workflows and the Update Service agree on their names, rules and wire forms. A concept the services pass between each other belongs here, while infrastructure such as settings and telemetry stays in [`common`](../common/README.md).

## Contents

- `Provider`: an external site whose anime pages the catalogue stores. `Provider::ALL` lists every provider in the order of the `provider` lookup table.
- `EntityType`: a work, character or episode, which is also what a provider page describes. The variants follow the `shared_proto.v1.EntityType` numbers.
- `ApprovalKind`: the category of an item in the approval queue (`review_case`, `risky_change`, `suggested_edit`, `dead_page`, `character_match`, `link_check`, `ai_draft`, `proposed_atmosphere`, `proposed_mood`). `ApprovalKind::ALL` lists every kind in `approval_kind` lookup table order.
- `Address` and `PageKey`: one provider page. A page key is built only through `PageKey::new`, which checks the address against its provider's rules for that entity type, so a numeric address has no leading zero, a MAL episode address is `<work id>:<episode number>`, and a Kitsu, Anime-Planet or AnimeSchedule slug may not be `.` or `..`, or hold whitespace, control, uppercase or invisible characters or any of `/ ? # \ % :`. Real slugs hold other punctuation and non-ASCII letters, such as `senryuu_shoujo` or `xue-zhong-han-dao-xíng`, so these are allowed.
- `KeyError` and `ApprovalKindError`: why a provider name, entity type, page address or approval kind was refused. `KeyError`'s `is_unknown_provider`, `is_unknown_entity_type`, `is_unspecified_entity_type` and `is_invalid_address` tell the cases apart, so each service answers with its own status code. A refused provider, entity type or approval kind message ends with the accepted values, and `build_proto_entity_type_choices` (`proto` feature) gives services the same list of proto entity types for their own messages.

Every value is written by its lookup name (`mal`, `anime_planet`, `episode`), the same name the PostgreSQL lookup tables and the protos use.

## Features

Each feature adds the conversions one consumer needs and changes nothing else.

| Feature | Adds | Used by |
| --- | --- | --- |
| `proto` | `From` and `TryFrom` for the `shared_proto.v1` `EntityType` and `PageKey` messages, and `TryFrom<i32>` for a message's `entity_type` number | `postgres_db`, `postgres_service`, `update_service` |
| `serde` | `Serialize` and `Deserialize`. A page key is an object with `provider`, `entity_type` and `address` fields, and reading one checks its address | `temporal_workflows` |
| `sqlx` | `Type` and `Decode` for reading PostgreSQL `text` lookup columns | `postgres_db` |

## Layout

- `src/approval_kind.rs` holds `ApprovalKind` and `ApprovalKindError`.
- `src/provider.rs` holds `Provider` and its address rules.
- `src/entity_type.rs` holds `EntityType`.
- `src/page_key.rs` holds `Address` and `PageKey`.
- `src/error.rs` holds `KeyError`.
- `src/proto.rs` and `src/sql.rs` hold the `proto` and `sqlx` conversions.

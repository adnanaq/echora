# `echora_domain`

Domain types that every Echora Rust service shares, so the PostgreSQL Service, the Temporal workflows and the Update Service agree on their names, rules and wire forms. A concept the services pass between each other belongs here, while infrastructure such as settings and telemetry stays in [`common`](../common/README.md).

## Contents

- `Provider`: an external site whose anime pages the catalogue stores. `Provider::ALL` lists every provider in the order of the `provider` lookup table.
- `EntityType`: a work, character or episode, which is also what a provider page describes. The variants follow the `shared_proto.v1.EntityType` numbers.
- `CorrectableField`: one field that an approved correction may override, with its `CorrectionValueType` (what kind of value it holds) and its `CorrectableFieldKind`. An `EntityDetail`, such as a title or source material, says what the entity is and does not change. A `ReleaseSchedule` field, such as an air date, the status or the episode count, can change until the work has finished, so its correction can go out of date. `EntityType::get_correctable_fields` lists them for an entity type, and `EntityType::find_correctable_field` finds one by its exact name. The merge in `libs/enrichment` keeps the same names, and `scripts/check_postgres_schema.py` fails when the two differ or a value type does not match the model.
- `CatalogueChange`: whether an entity was created, updated or deleted, which its catalogue event reports.
- `ApprovalKind`: the category of an item in the approval queue (`review_case`, `risky_change`, `suggested_edit`, `dead_page`, `character_match`, `link_check`, `ai_draft`, `proposed_atmosphere`, `proposed_mood`). `ApprovalKind::ALL` lists every kind in `approval_kind` lookup table order.
- `AnimeType`, `AnimeStatus`, `AnimeRating`, `AnimeSeason`, `SourceMaterialType`, `CharacterRole`, `CompanyRole`, `AnimeRelationType`, `SourceMaterialRelationType` and `AnimeImageType`: the values of one lookup table each, with the text the table stores, such as `TV SPECIAL`. They have no value for "unspecified", so each caller decides what an unset proto field means. Words that providers or people add to, such as genres and tags, are rows and never enums.
- `Address` and `PageKey`: one provider page. A page key is built only through `PageKey::new`, which checks the address against its provider's rules for that entity type, so a numeric address has no leading zero, a MAL episode address is `<work id>:<episode number>`, and a Kitsu, Anime-Planet or AnimeSchedule slug may not be `.` or `..`, or hold whitespace, control, uppercase or invisible characters or any of `/ ? # \ % :`. Real slugs hold other punctuation and non-ASCII letters, such as `senryuu_shoujo` or `xue-zhong-han-dao-xíng`, so these are allowed.
- `KeyError` and `ApprovalKindError`: why a provider name, entity type, page address or approval kind was refused. `KeyError`'s `is_unknown_provider`, `is_unknown_entity_type`, `is_unspecified_entity_type` and `is_invalid_address` tell the cases apart, so each service answers with its own status code. A refused provider, entity type or approval kind message ends with the accepted values, and `build_proto_entity_type_choices` (`proto` feature) gives services the same list of proto entity types for their own messages.
- `LookupValueError`: why a text or proto number is no value of a lookup enum. Its message names the list, the refused value and the accepted ones, and `is_unspecified` tells an unset proto field from an unknown number.

Every value is written by its lookup name (`mal`, `anime_planet`, `episode`), the same name the PostgreSQL lookup tables and the protos use.

## Features

Each feature adds the conversions one consumer needs and changes nothing else.

| Feature | Adds | Used by |
| --- | --- | --- |
| `proto` | `From` and `TryFrom` for the `shared_proto.v1` `EntityType` and `PageKey` messages, and for the lookup enums the protos define, and `TryFrom<i32>` for the enum numbers messages carry | `postgres_service`, `update_service` |
| `serde` | `Serialize` and `Deserialize`. A page key is an object with `provider`, `entity_type` and `address` fields, and reading one checks its address | `temporal_workflows` |
| `sqlx` | `Type` and `Decode` for reading PostgreSQL `text` lookup columns and arrays of them | `postgres_db` |

## Layout

- `src/approval_kind.rs` holds `ApprovalKind` and `ApprovalKindError`.
- `src/provider.rs` holds `Provider` and its address rules.
- `src/entity_type.rs` holds `EntityType`.
- `src/correctable_field.rs` holds the correctable fields of each entity type.
- `src/catalogue_change.rs` holds `CatalogueChange`.
- `src/lookup_enum.rs` holds the lookup enums and `LookupValueError`.
- `src/page_key.rs` holds `Address` and `PageKey`.
- `src/error.rs` holds `KeyError`.
- `src/proto.rs` and `src/sql.rs` hold the `proto` and `sqlx` conversions.

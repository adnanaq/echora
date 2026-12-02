//! Protobuf request parsing and response mapping for work creation, page lookups, relinking, and deletion.

// Rust guideline compliant 2026-10-09

use echora_domain::PageKey;
use echora_protos::postgres_service_proto::v1::{
    CreateAnimeRequest, CreateAnimeResponse, DeleteAnimeRequest, DeleteAnimeResponse,
    FindEntitiesByPagesRequest, FindEntitiesByPagesResponse, NewAnime as ProtoNewAnime,
    PageMove as ProtoPageMove, PageOwner as ProtoPageOwner, RelinkPagesRequest,
    RelinkPagesResponse,
};
use echora_protos::shared_proto::v1::PageKey as ProtoPageKey;
use postgres_db::{DeleteAnimeOutcome, NewAnimeInput, PageMoveInput, PageOwnerRecord};
use tonic::Status;
use uuid::Uuid;

use crate::service::{parse_page_key, parse_uuid_arg};

/// Validated arguments extracted from a [`DeleteAnimeRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DeleteAnimeArgs {
    /// UUID of the work to soft-delete.
    pub(crate) anime_id: Uuid,
    /// Expected stored version for optimistic concurrency control.
    pub(crate) expected_version: i64,
    /// Optional surviving work UUID when the deletion represents a merge.
    pub(crate) merged_into_anime_id: Option<Uuid>,
}

/// Parses a `FindEntitiesByPagesRequest` into validated [`PageKey`] values.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` if any page key fails provider, entity type, or address validation.
pub(crate) fn parse_find_entities_request(
    request_payload: FindEntitiesByPagesRequest,
) -> Result<Vec<PageKey>, Status> {
    let FindEntitiesByPagesRequest { page_keys } = request_payload;
    page_keys.into_iter().map(parse_page_key).collect()
}

/// Maps stored [`PageOwnerRecord`] rows into a [`FindEntitiesByPagesResponse`].
#[must_use]
pub(crate) fn build_find_entities_response(
    page_owners: Vec<PageOwnerRecord>,
) -> FindEntitiesByPagesResponse {
    FindEntitiesByPagesResponse {
        page_owners: page_owners
            .into_iter()
            .map(|page_owner| ProtoPageOwner {
                page_key: Some(ProtoPageKey::from(page_owner.page_key)),
                entity_id: page_owner.entity_id.to_string(),
                is_partial_source: page_owner.is_partial_source,
                version: page_owner.version,
            })
            .collect(),
    }
}

/// Parses a `CreateAnimeRequest` into validated [`NewAnimeInput`] entries.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for an invalid work UUID or invalid page key.
pub(crate) fn parse_create_anime_request(
    request_payload: CreateAnimeRequest,
) -> Result<Vec<NewAnimeInput>, Status> {
    let CreateAnimeRequest { new_works } = request_payload;
    new_works
        .into_iter()
        .map(|proto_work| {
            let ProtoNewAnime {
                anime_id,
                source_pages,
                partial_source_pages,
            } = proto_work;
            let parsed_anime_id = parse_uuid_arg(&anime_id, "anime_id")?;
            let parsed_source_pages = source_pages
                .into_iter()
                .map(parse_page_key)
                .collect::<Result<Vec<_>, _>>()?;
            let parsed_partial_pages = partial_source_pages
                .into_iter()
                .map(parse_page_key)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(NewAnimeInput {
                anime_id: parsed_anime_id,
                source_pages: parsed_source_pages,
                partial_source_pages: parsed_partial_pages,
            })
        })
        .collect()
}

/// Maps newly created work UUIDs into a [`CreateAnimeResponse`].
#[must_use]
pub(crate) fn build_create_anime_response(created_anime_ids: Vec<Uuid>) -> CreateAnimeResponse {
    CreateAnimeResponse {
        created_anime_ids: created_anime_ids
            .into_iter()
            .map(|anime_id| anime_id.to_string())
            .collect(),
    }
}

/// Parses a `RelinkPagesRequest` into validated [`PageMoveInput`] entries.
///
/// An empty `from_anime_id` string maps to `None` (linking an unowned page).
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when a page key is missing or invalid, or when a work UUID is
/// malformed.
pub(crate) fn parse_relink_pages_request(
    request_payload: RelinkPagesRequest,
) -> Result<Vec<PageMoveInput>, Status> {
    let RelinkPagesRequest { page_moves } = request_payload;
    page_moves
        .into_iter()
        .map(|proto_move| {
            let ProtoPageMove {
                page_key,
                from_anime_id,
                to_anime_id,
                is_partial_source,
            } = proto_move;
            let raw_page_key = page_key
                .ok_or_else(|| Status::invalid_argument("page_moves.page_key must be provided"))?;
            let parsed_page_key = parse_page_key(raw_page_key)?;
            let parsed_from_id = if from_anime_id.is_empty() {
                None
            } else {
                Some(parse_uuid_arg(&from_anime_id, "from_anime_id")?)
            };
            let parsed_to_id = parse_uuid_arg(&to_anime_id, "to_anime_id")?;
            Ok(PageMoveInput {
                page_key: parsed_page_key,
                from_anime_id: parsed_from_id,
                to_anime_id: parsed_to_id,
                is_partial_source,
            })
        })
        .collect()
}

/// Maps affected work UUIDs into a [`RelinkPagesResponse`].
#[must_use]
pub(crate) fn build_relink_pages_response(affected_anime_ids: Vec<Uuid>) -> RelinkPagesResponse {
    RelinkPagesResponse {
        affected_anime_ids: affected_anime_ids
            .into_iter()
            .map(|anime_id| anime_id.to_string())
            .collect(),
    }
}

/// Parses a `DeleteAnimeRequest` into [`DeleteAnimeArgs`].
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when `anime_id` or `merged_into_anime_id` is not a valid UUID.
pub(crate) fn parse_delete_anime_request(
    request_payload: DeleteAnimeRequest,
) -> Result<DeleteAnimeArgs, Status> {
    let DeleteAnimeRequest {
        anime_id,
        expected_version,
        merged_into_anime_id,
    } = request_payload;
    let parsed_anime_id = parse_uuid_arg(&anime_id, "anime_id")?;
    let parsed_merged_into = merged_into_anime_id
        .as_deref()
        .map(|target_id| parse_uuid_arg(target_id, "merged_into_anime_id"))
        .transpose()?;
    Ok(DeleteAnimeArgs {
        anime_id: parsed_anime_id,
        expected_version,
        merged_into_anime_id: parsed_merged_into,
    })
}

/// Maps a [`DeleteAnimeOutcome`] into a [`DeleteAnimeResponse`].
#[must_use]
pub(crate) fn build_delete_anime_response(
    delete_outcome: DeleteAnimeOutcome,
) -> DeleteAnimeResponse {
    DeleteAnimeResponse {
        has_changed: delete_outcome.has_changed,
        version: delete_outcome.version,
    }
}

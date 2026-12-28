//! Protobuf request parsing and response mapping for work creation, page lookups, relinking, and deletion.

use echora_domain::PageKey;
use echora_protos::postgres_service_proto::v1::{
    AnimeSourcePage as ProtoAnimeSourcePage, CreateAnimeRequest, CreateAnimeResponse,
    DeleteAnimeRequest, DeleteAnimeResponse, FindEntitiesByPagesRequest,
    FindEntitiesByPagesResponse, ListAnimeSourcePagesRequest, ListAnimeSourcePagesResponse,
    NewAnime as ProtoNewAnime, PageMove as ProtoPageMove, PageOwner as ProtoPageOwner,
    PageRename as ProtoPageRename, RelinkPagesRequest, RelinkPagesResponse,
};
use echora_protos::shared_proto::v1::PageKey as ProtoPageKey;
use postgres_db::{
    AnimeSourcePageRecord, DeleteAnimeInput, DeleteAnimeOutcome, NewAnimeInput, PageMoveInput,
    PageOwnerRecord, PageRenameInput,
};
use tonic::Status;
use uuid::{Uuid, Version};

use crate::service::{parse_page_key, parse_uuid_arg};

/// Parses an entity ID string field, rejecting malformed or non-UUIDv7 values.
fn parse_entity_id(raw_value: &str, field_name: &str) -> Result<Uuid, Status> {
    let parsed_uuid = parse_uuid_arg(raw_value, field_name)?;
    if parsed_uuid.get_version() != Some(Version::SortRand) {
        return Err(Status::invalid_argument(format!(
            "{field_name} must be a UUIDv7, got {parsed_uuid}"
        )));
    }
    Ok(parsed_uuid)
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
    page_keys
        .into_iter()
        .map(|page_key| parse_page_key(page_key, "page_keys"))
        .collect()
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

/// Parses a `ListAnimeSourcePagesRequest` into work UUIDs.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` naming the first malformed work ID.
pub(crate) fn parse_list_anime_source_pages_request(
    request_payload: ListAnimeSourcePagesRequest,
) -> Result<Vec<Uuid>, Status> {
    let ListAnimeSourcePagesRequest { anime_ids } = request_payload;
    anime_ids
        .iter()
        .map(|anime_id| parse_uuid_arg(anime_id, "anime_ids"))
        .collect()
}

/// Maps stored [`AnimeSourcePageRecord`] rows into a [`ListAnimeSourcePagesResponse`].
#[must_use]
pub(crate) fn build_list_anime_source_pages_response(
    source_pages: Vec<AnimeSourcePageRecord>,
) -> ListAnimeSourcePagesResponse {
    ListAnimeSourcePagesResponse {
        source_pages: source_pages
            .into_iter()
            .map(|source_page| ProtoAnimeSourcePage {
                anime_id: source_page.anime_id.to_string(),
                page_key: Some(ProtoPageKey::from(source_page.page_key)),
                is_missing_or_dead: source_page.is_missing_or_dead,
            })
            .collect(),
    }
}

/// Parses a `CreateAnimeRequest` into validated [`NewAnimeInput`] entries.
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` for a non-`UUIDv7` work ID or invalid page key.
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
            let parsed_anime_id = parse_entity_id(&anime_id, "anime_id")?;
            let parsed_source_pages = source_pages
                .into_iter()
                .map(|page_key| parse_page_key(page_key, "new_works.source_pages"))
                .collect::<Result<Vec<_>, _>>()?;
            let parsed_partial_pages = partial_source_pages
                .into_iter()
                .map(|page_key| parse_page_key(page_key, "new_works.partial_source_pages"))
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

/// Parsed `RelinkPagesRequest` inputs passed to [`postgres_db::relink_pages`].
#[derive(Debug)]
pub(crate) struct ParsedRelinkPagesRequest {
    pub page_moves: Vec<PageMoveInput>,
    pub page_renames: Vec<PageRenameInput>,
    pub create_anime_ids: Vec<Uuid>,
}

/// Parses a `RelinkPagesRequest` into validated page moves, page renames, and split work IDs.
///
/// An empty `from_anime_id` string maps to `None` (linking an unowned page).
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when a page key is missing or invalid, when a work UUID is
/// malformed, or when a `create_anime_ids` entry is not a `UUIDv7`.
pub(crate) fn parse_relink_pages_request(
    request_payload: RelinkPagesRequest,
) -> Result<ParsedRelinkPagesRequest, Status> {
    let RelinkPagesRequest {
        page_moves,
        page_renames,
        create_anime_ids,
    } = request_payload;
    let create_anime_ids = create_anime_ids
        .iter()
        .map(|anime_id| parse_entity_id(anime_id, "create_anime_ids"))
        .collect::<Result<Vec<_>, Status>>()?;
    let page_renames = page_renames
        .into_iter()
        .map(parse_proto_page_rename)
        .collect::<Result<Vec<_>, Status>>()?;
    let page_moves = page_moves
        .into_iter()
        .map(parse_proto_page_move)
        .collect::<Result<Vec<_>, Status>>()?;
    Ok(ParsedRelinkPagesRequest {
        page_moves,
        page_renames,
        create_anime_ids,
    })
}

/// Parses one proto `PageRename` into a [`PageRenameInput`].
fn parse_proto_page_rename(proto_rename: ProtoPageRename) -> Result<PageRenameInput, Status> {
    let ProtoPageRename {
        old_page_key,
        new_page_key,
    } = proto_rename;
    let old_page_key = old_page_key
        .ok_or_else(|| Status::invalid_argument("page_renames.old_page_key must be provided"))?;
    let new_page_key = new_page_key
        .ok_or_else(|| Status::invalid_argument("page_renames.new_page_key must be provided"))?;
    Ok(PageRenameInput {
        old_page_key: parse_page_key(old_page_key, "page_renames.old_page_key")?,
        new_page_key: parse_page_key(new_page_key, "page_renames.new_page_key")?,
    })
}

/// Parses one proto `PageMove` into a [`PageMoveInput`].
fn parse_proto_page_move(proto_move: ProtoPageMove) -> Result<PageMoveInput, Status> {
    let ProtoPageMove {
        page_key,
        from_anime_id,
        to_anime_id,
        is_partial_source,
    } = proto_move;
    let raw_page_key =
        page_key.ok_or_else(|| Status::invalid_argument("page_moves.page_key must be provided"))?;
    let parsed_page_key = parse_page_key(raw_page_key, "page_moves.page_key")?;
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

/// Parses a `DeleteAnimeRequest` into [`DeleteAnimeInput`].
///
/// # Errors
///
/// Returns `INVALID_ARGUMENT` when `anime_id` or `merged_into_anime_id` is not a valid UUID.
pub(crate) fn parse_delete_anime_request(
    request_payload: DeleteAnimeRequest,
) -> Result<DeleteAnimeInput, Status> {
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
    Ok(DeleteAnimeInput {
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

#[cfg(test)]
mod tests {
    use echora_domain::{EntityType, Provider};
    use echora_protos::shared_proto::v1::EntityType as ProtoEntityType;
    use tonic::Code;

    use super::*;

    fn build_proto_page_key(
        provider: Provider,
        entity_type: EntityType,
        address: &str,
    ) -> ProtoPageKey {
        ProtoPageKey::from(PageKey::new(provider, entity_type, address).expect("valid page key"))
    }

    #[test]
    fn parse_and_build_find_entities_round_trip_and_rejects_bad_page_key() {
        let parsed = parse_find_entities_request(FindEntitiesByPagesRequest {
            page_keys: vec![build_proto_page_key(Provider::Mal, EntityType::Anime, "21")],
        })
        .expect("valid page key");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].provider(), Provider::Mal);

        let invalid_status = parse_find_entities_request(FindEntitiesByPagesRequest {
            page_keys: vec![ProtoPageKey {
                provider: "unknown".to_owned(),
                entity_type: ProtoEntityType::Anime as i32,
                address: "21".to_owned(),
            }],
        })
        .expect_err("unknown provider rejected");
        assert_eq!(invalid_status.code(), Code::InvalidArgument);

        let entity_id = Uuid::now_v7();
        let response = build_find_entities_response(vec![PageOwnerRecord {
            page_key: parsed[0].clone(),
            entity_id,
            is_partial_source: true,
            version: 7,
        }]);
        assert_eq!(response.page_owners.len(), 1);
        assert_eq!(response.page_owners[0].entity_id, entity_id.to_string());
        assert!(response.page_owners[0].is_partial_source);
        assert_eq!(response.page_owners[0].version, 7);
    }

    #[test]
    fn parse_create_anime_validates_fields_and_builds_response() {
        let valid_id = Uuid::now_v7();
        let parsed = parse_create_anime_request(CreateAnimeRequest {
            new_works: vec![ProtoNewAnime {
                anime_id: valid_id.to_string(),
                source_pages: vec![build_proto_page_key(Provider::Mal, EntityType::Anime, "21")],
                partial_source_pages: vec![build_proto_page_key(
                    Provider::AniList,
                    EntityType::Anime,
                    "21",
                )],
            }],
        })
        .expect("valid UUIDv7 create request");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].anime_id, valid_id);
        assert_eq!(parsed[0].source_pages.len(), 1);
        assert_eq!(parsed[0].partial_source_pages.len(), 1);

        for rejected_id in [
            "not-a-uuid".to_owned(),
            Uuid::nil().to_string(),
            "550e8400-e29b-41d4-a716-446655440000".to_owned(),
        ] {
            let status = parse_create_anime_request(CreateAnimeRequest {
                new_works: vec![ProtoNewAnime {
                    anime_id: rejected_id,
                    source_pages: Vec::new(),
                    partial_source_pages: Vec::new(),
                }],
            })
            .expect_err("non-UUIDv7 rejected");
            assert_eq!(status.code(), Code::InvalidArgument);
        }

        let bad_source_status = parse_create_anime_request(CreateAnimeRequest {
            new_works: vec![ProtoNewAnime {
                anime_id: valid_id.to_string(),
                source_pages: vec![ProtoPageKey {
                    provider: "mal".to_owned(),
                    entity_type: ProtoEntityType::Anime as i32,
                    address: "bad-address".to_owned(),
                }],
                partial_source_pages: Vec::new(),
            }],
        })
        .expect_err("invalid source page rejected");
        assert_eq!(bad_source_status.code(), Code::InvalidArgument);

        let bad_partial_status = parse_create_anime_request(CreateAnimeRequest {
            new_works: vec![ProtoNewAnime {
                anime_id: valid_id.to_string(),
                source_pages: Vec::new(),
                partial_source_pages: vec![ProtoPageKey {
                    provider: "mal".to_owned(),
                    entity_type: ProtoEntityType::Anime as i32,
                    address: "bad-address".to_owned(),
                }],
            }],
        })
        .expect_err("invalid partial page rejected");
        assert_eq!(bad_partial_status.code(), Code::InvalidArgument);

        let response = build_create_anime_response(vec![valid_id]);
        assert_eq!(response.created_anime_ids, vec![valid_id.to_string()]);
    }

    #[test]
    fn parse_requests_unspecified_entity_type_names_request_field() {
        let valid_page = build_proto_page_key(Provider::Mal, EntityType::Anime, "21");
        let mut untyped_page = valid_page.clone();
        untyped_page.entity_type = ProtoEntityType::Unspecified as i32;
        let build_new_work = |source_pages, partial_source_pages| CreateAnimeRequest {
            new_works: vec![ProtoNewAnime {
                anime_id: Uuid::now_v7().to_string(),
                source_pages,
                partial_source_pages,
            }],
        };
        let build_rename = |old_page_key: &ProtoPageKey, new_page_key: &ProtoPageKey| {
            parse_relink_pages_request(RelinkPagesRequest {
                page_renames: vec![ProtoPageRename {
                    old_page_key: Some(old_page_key.clone()),
                    new_page_key: Some(new_page_key.clone()),
                }],
                ..RelinkPagesRequest::default()
            })
        };

        for (refused_request, field_name) in [
            (
                parse_find_entities_request(FindEntitiesByPagesRequest {
                    page_keys: vec![untyped_page.clone()],
                })
                .map(drop),
                "page_keys",
            ),
            (
                parse_create_anime_request(build_new_work(vec![untyped_page.clone()], Vec::new()))
                    .map(drop),
                "new_works.source_pages",
            ),
            (
                parse_create_anime_request(build_new_work(Vec::new(), vec![untyped_page.clone()]))
                    .map(drop),
                "new_works.partial_source_pages",
            ),
            (
                build_rename(&untyped_page, &valid_page).map(drop),
                "page_renames.old_page_key",
            ),
            (
                build_rename(&valid_page, &untyped_page).map(drop),
                "page_renames.new_page_key",
            ),
            (
                parse_relink_pages_request(RelinkPagesRequest {
                    page_moves: vec![ProtoPageMove {
                        page_key: Some(untyped_page.clone()),
                        ..ProtoPageMove::default()
                    }],
                    ..RelinkPagesRequest::default()
                })
                .map(drop),
                "page_moves.page_key",
            ),
        ] {
            let status = refused_request.expect_err(field_name);
            assert_eq!(status.code(), Code::InvalidArgument);
            assert!(
                status.message().starts_with(&format!(
                    "{field_name}.entity_type must be specified; expected "
                )),
                "{status:?}"
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one test covers every refused move and rename field and the response"
    )]
    fn parse_relink_pages_validates_fields_and_builds_response() {
        let from_id = Uuid::now_v7();
        let to_id = Uuid::now_v7();
        let page = build_proto_page_key(Provider::Mal, EntityType::Anime, "21");

        let parsed = parse_relink_pages_request(RelinkPagesRequest {
            page_moves: vec![
                ProtoPageMove {
                    page_key: Some(page.clone()),
                    from_anime_id: String::new(),
                    to_anime_id: to_id.to_string(),
                    is_partial_source: false,
                },
                ProtoPageMove {
                    page_key: Some(page.clone()),
                    from_anime_id: from_id.to_string(),
                    to_anime_id: to_id.to_string(),
                    is_partial_source: true,
                },
            ],
            page_renames: vec![ProtoPageRename {
                old_page_key: Some(build_proto_page_key(
                    Provider::AnimePlanet,
                    EntityType::Anime,
                    "old-slug",
                )),
                new_page_key: Some(build_proto_page_key(
                    Provider::AnimePlanet,
                    EntityType::Anime,
                    "new-slug",
                )),
            }],
            create_anime_ids: vec![to_id.to_string()],
        })
        .expect("valid relink request");
        assert_eq!(parsed.page_moves[0].from_anime_id, None);
        assert_eq!(parsed.page_moves[1].from_anime_id, Some(from_id));
        assert!(parsed.page_moves[1].is_partial_source);
        assert_eq!(
            parsed.page_renames[0].old_page_key.to_string(),
            "anime_planet:anime:old-slug"
        );
        assert_eq!(
            parsed.page_renames[0].new_page_key.to_string(),
            "anime_planet:anime:new-slug"
        );
        assert_eq!(parsed.create_anime_ids, vec![to_id]);

        let non_v7_create_status = parse_relink_pages_request(RelinkPagesRequest {
            page_moves: Vec::new(),
            page_renames: Vec::new(),
            create_anime_ids: vec!["550e8400-e29b-41d4-a716-446655440000".to_owned()],
        })
        .expect_err("non-UUIDv7 create_anime_ids rejected");
        assert_eq!(non_v7_create_status.code(), Code::InvalidArgument);

        let missing_new_page_status = parse_relink_pages_request(RelinkPagesRequest {
            page_moves: Vec::new(),
            page_renames: vec![ProtoPageRename {
                old_page_key: Some(page.clone()),
                new_page_key: None,
            }],
            create_anime_ids: Vec::new(),
        })
        .expect_err("missing new_page_key rejected");
        let missing_old_page_status = parse_relink_pages_request(RelinkPagesRequest {
            page_moves: Vec::new(),
            page_renames: vec![ProtoPageRename {
                old_page_key: None,
                new_page_key: Some(page.clone()),
            }],
            create_anime_ids: Vec::new(),
        })
        .expect_err("missing old_page_key rejected");
        assert_eq!(
            missing_old_page_status.message(),
            "page_renames.old_page_key must be provided"
        );
        assert_eq!(missing_new_page_status.code(), Code::InvalidArgument);
        assert_eq!(
            missing_new_page_status.message(),
            "page_renames.new_page_key must be provided"
        );

        let missing_page_status = parse_relink_pages_request(RelinkPagesRequest {
            page_moves: vec![ProtoPageMove {
                page_key: None,
                from_anime_id: String::new(),
                to_anime_id: to_id.to_string(),
                is_partial_source: false,
            }],
            page_renames: Vec::new(),
            create_anime_ids: Vec::new(),
        })
        .expect_err("missing page_key rejected");
        assert_eq!(missing_page_status.code(), Code::InvalidArgument);

        let bad_from_status = parse_relink_pages_request(RelinkPagesRequest {
            page_moves: vec![ProtoPageMove {
                page_key: Some(page.clone()),
                from_anime_id: "invalid".to_owned(),
                to_anime_id: to_id.to_string(),
                is_partial_source: false,
            }],
            page_renames: Vec::new(),
            create_anime_ids: Vec::new(),
        })
        .expect_err("invalid from_anime_id rejected");
        assert_eq!(bad_from_status.code(), Code::InvalidArgument);

        let bad_to_status = parse_relink_pages_request(RelinkPagesRequest {
            page_moves: vec![ProtoPageMove {
                page_key: Some(page),
                from_anime_id: String::new(),
                to_anime_id: "invalid".to_owned(),
                is_partial_source: false,
            }],
            page_renames: Vec::new(),
            create_anime_ids: Vec::new(),
        })
        .expect_err("invalid to_anime_id rejected");
        assert_eq!(bad_to_status.code(), Code::InvalidArgument);

        let response = build_relink_pages_response(vec![from_id, to_id]);
        assert_eq!(
            response.affected_anime_ids,
            vec![from_id.to_string(), to_id.to_string()]
        );
    }

    #[test]
    fn parse_list_anime_source_pages_validates_ids_and_builds_response() {
        let anime_id = Uuid::now_v7();
        assert_eq!(
            parse_list_anime_source_pages_request(ListAnimeSourcePagesRequest {
                anime_ids: vec![anime_id.to_string()],
            })
            .expect("valid request"),
            vec![anime_id]
        );
        let bad_id_status = parse_list_anime_source_pages_request(ListAnimeSourcePagesRequest {
            anime_ids: vec!["not-a-uuid".to_owned()],
        })
        .expect_err("malformed ID refused");
        assert_eq!(bad_id_status.code(), Code::InvalidArgument);

        let page_key = PageKey::new(Provider::Mal, EntityType::Anime, "21").expect("valid key");
        let response = build_list_anime_source_pages_response(vec![AnimeSourcePageRecord {
            anime_id,
            page_key: page_key.clone(),
            is_missing_or_dead: true,
        }]);
        assert_eq!(
            response.source_pages,
            vec![ProtoAnimeSourcePage {
                anime_id: anime_id.to_string(),
                page_key: Some(ProtoPageKey::from(page_key)),
                is_missing_or_dead: true,
            }]
        );
    }

    #[test]
    fn parse_delete_anime_validates_uuids_and_builds_response() {
        let anime_id = Uuid::now_v7();
        let survivor_id = Uuid::now_v7();

        let parsed_with_survivor = parse_delete_anime_request(DeleteAnimeRequest {
            anime_id: anime_id.to_string(),
            expected_version: 3,
            merged_into_anime_id: Some(survivor_id.to_string()),
        })
        .expect("valid delete request with survivor");
        assert_eq!(
            parsed_with_survivor,
            DeleteAnimeInput {
                anime_id,
                expected_version: 3,
                merged_into_anime_id: Some(survivor_id),
            }
        );

        let parsed_standalone = parse_delete_anime_request(DeleteAnimeRequest {
            anime_id: anime_id.to_string(),
            expected_version: 1,
            merged_into_anime_id: None,
        })
        .expect("valid standalone delete request");
        assert_eq!(parsed_standalone.merged_into_anime_id, None);

        let bad_anime_status = parse_delete_anime_request(DeleteAnimeRequest {
            anime_id: "bad".to_owned(),
            expected_version: 1,
            merged_into_anime_id: None,
        })
        .expect_err("invalid anime_id rejected");
        assert_eq!(bad_anime_status.code(), Code::InvalidArgument);

        let empty_merged_into_status = parse_delete_anime_request(DeleteAnimeRequest {
            anime_id: anime_id.to_string(),
            expected_version: 1,
            merged_into_anime_id: Some(String::new()),
        })
        .expect_err("empty merged_into_anime_id rejected");
        assert_eq!(empty_merged_into_status.code(), Code::InvalidArgument);

        let response = build_delete_anime_response(DeleteAnimeOutcome {
            has_changed: true,
            version: 4,
        });
        assert!(response.has_changed);
        assert_eq!(response.version, 4);
    }
}

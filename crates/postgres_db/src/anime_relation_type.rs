//! Rules for the relation type between two works: inverses, ranking and the type of a pair.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::fmt;

use echora_domain::Provider;

/// Reports a relation type that is not an `anime_relation_type` lookup value.
///
/// The caller knows whether the type was requested or stored, so it chooses the class of its
/// own [`Error`](crate::Error), which captures the backtrace.
#[derive(Debug)]
pub(crate) struct UnknownRelationTypeError(String);

impl fmt::Display for UnknownRelationTypeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "unknown anime_relation_type {:?}", self.0)
    }
}

impl std::error::Error for UnknownRelationTypeError {}

/// Providers in the order their relation types win a tie, most trusted first.
///
/// The Enrichment Service ranks providers in the same order (`PROVIDER_PRIORITY` in
/// `relationship_merger.py`), and `scripts/check_postgres_schema.py` fails when the two differ.
/// A provider not listed here, such as one fetched for the first time, ranks after every listed
/// one, so its relations never outrank the others' until it is placed.
const RELATION_PROVIDER_PRIORITY: [Provider; 7] = [
    Provider::Mal,
    Provider::AniList,
    Provider::AniDb,
    Provider::AnimePlanet,
    Provider::AniSearch,
    Provider::AnimeSchedule,
    Provider::Kitsu,
];

/// Resolves the one relation type each of two works has towards the other.
///
/// `outgoing` holds the `(provider, relation type)` relations the first work's pages give for
/// the second, and `incoming` those the second work's pages give for the first. The result is
/// the type from the first work to the second, then the type back.
///
/// One relation decides the pair, whichever work's page gives it:
///
/// - a specific type such as `SEQUEL` beats `SAME_FRANCHISE`, which names a link without saying
///   how, and `SAME_FRANCHISE` beats `OTHER`, which says nothing;
/// - then the provider earliest in [`RELATION_PROVIDER_PRIORITY`] wins;
/// - a provider that contradicts itself gives the type that agrees with the most relations;
/// - then the first type in alphabetical order wins, and a relation in `outgoing` before one in
///   `incoming`, so the result never depends on the order the relations are read in.
///
/// The other work keeps its own highest ranked type that agrees with the deciding one, so a
/// `SPIN_OFF` answered by `PARENT_STORY` stays a `SPIN_OFF`. It keeps `OTHER` only when its
/// pages say nothing else. Without such a type it gets the inverse. Only a type with no
/// inverse leaves that work with its own highest ranked type, or with none when its pages say
/// nothing.
///
/// # Errors
///
/// Returns an error naming a relation type that is not a known lookup value.
pub(crate) fn resolve_pair_relation_types(
    outgoing: &BTreeSet<(Provider, String)>,
    incoming: &BTreeSet<(Provider, String)>,
) -> Result<(Option<String>, Option<String>), UnknownRelationTypeError> {
    let mut deciding_relation = None;
    for (is_incoming, own_relations, answering_relations) in
        [(false, outgoing, incoming), (true, incoming, outgoing)]
    {
        for (provider, relation_type) in own_relations {
            let mut agreeing_count = own_relations
                .iter()
                .filter(|(_, stated_type)| stated_type == relation_type)
                .count();
            for (_, answering_type) in answering_relations {
                agreeing_count += usize::from(is_agreeing_answer(relation_type, answering_type)?);
            }
            let rank = (
                rank_relation_type(relation_type),
                rank_relation_provider(*provider),
                Reverse(agreeing_count),
                relation_type,
                is_incoming,
            );
            if deciding_relation.is_none_or(|deciding_rank| rank < deciding_rank) {
                deciding_relation = Some(rank);
            }
        }
    }
    let Some((_, _, _, deciding_type, is_incoming)) = deciding_relation else {
        return Ok((None, None));
    };

    let other_work_relations = if is_incoming { outgoing } else { incoming };
    let has_only_other = other_work_relations
        .iter()
        .all(|(_, stated_type)| stated_type == "OTHER");
    let mut agreeing_relations = Vec::new();
    for relation in other_work_relations {
        let can_keep_type = has_only_other || relation.1 != "OTHER";
        if can_keep_type && is_agreeing_answer(deciding_type, &relation.1)? {
            agreeing_relations.push(relation);
        }
    }
    let answering_type = match find_top_ranked_type(agreeing_relations) {
        Some(agreeing_type) => Some(agreeing_type),
        None => invert_anime_relation_type(deciding_type)?
            .or_else(|| find_top_ranked_type(other_work_relations)),
    }
    .map(str::to_owned);

    let deciding_type = Some(deciding_type.clone());
    Ok(if is_incoming {
        (answering_type, deciding_type)
    } else {
        (deciding_type, answering_type)
    })
}

/// Finds the type that [`rank_provider_relation`] ranks first among one work's relations.
fn find_top_ranked_type<'a>(
    relations: impl IntoIterator<Item = &'a (Provider, String)>,
) -> Option<&'a str> {
    relations
        .into_iter()
        .min_by_key(|relation| rank_provider_relation(relation))
        .map(|(_, relation_type)| relation_type.as_str())
}

/// Ranks one `(provider, relation type)` relation, where the lowest rank is picked first.
///
/// The order is how much the type says, then [`RELATION_PROVIDER_PRIORITY`], then the alphabet.
pub(crate) fn rank_provider_relation(
    (provider, relation_type): &(Provider, String),
) -> (u8, usize, &str) {
    (
        rank_relation_type(relation_type),
        rank_relation_provider(*provider),
        relation_type,
    )
}

/// Checks whether `answering_type`, stated by the target work, agrees with `relation_type`.
///
/// Two types agree when one is the inverse of the other. `PARENT_STORY` also agrees with
/// `SUMMARY`, `CHARACTER` and `OTHER`: `AniList` answers each of them with its parent relation,
/// which names the work the entry hangs under without saying how.
///
/// # Errors
///
/// Returns an error naming a relation type that is not a known lookup value.
fn is_agreeing_answer(
    relation_type: &str,
    answering_type: &str,
) -> Result<bool, UnknownRelationTypeError> {
    Ok(
        invert_anime_relation_type(relation_type)? == Some(answering_type)
            || invert_anime_relation_type(answering_type)? == Some(relation_type)
            || matches!(
                (relation_type, answering_type),
                ("PARENT_STORY", "SUMMARY" | "CHARACTER" | "OTHER")
                    | ("SUMMARY" | "CHARACTER" | "OTHER", "PARENT_STORY")
            ),
    )
}

/// Ranks a relation type by how much it says: specific first, then general, then nothing.
fn rank_relation_type(relation_type: &str) -> u8 {
    match relation_type {
        "SAME_FRANCHISE" => 1,
        "OTHER" => 2,
        _ => 0,
    }
}

/// Ranks a provider by [`RELATION_PROVIDER_PRIORITY`], placing an unlisted provider last.
fn rank_relation_provider(provider: Provider) -> usize {
    RELATION_PROVIDER_PRIORITY
        .iter()
        .position(|&listed_provider| listed_provider == provider)
        .unwrap_or(RELATION_PROVIDER_PRIORITY.len())
}

/// Returns the inverse `graph_edge_type` for a directed anime relation.
///
/// # Errors
///
/// Returns an error naming a `relation_type` that is not a recognized `anime_relation_type`
/// lookup value. The caller knows whether the type was requested or stored.
pub(crate) fn invert_anime_relation_type(
    relation_type: &str,
) -> Result<Option<&'static str>, UnknownRelationTypeError> {
    match relation_type {
        "SEQUEL" => Ok(Some("PREQUEL")),
        "PREQUEL" => Ok(Some("SEQUEL")),
        "SPIN_OFF" | "SIDE_STORY" => Ok(Some("PARENT_STORY")),
        "PARENT_STORY" => Ok(Some("SIDE_STORY")),
        "SUMMARY" => Ok(Some("FULL_STORY")),
        "FULL_STORY" => Ok(Some("SUMMARY")),
        "SAME_FRANCHISE" => Ok(Some("SAME_FRANCHISE")),
        "SAME_SETTING" => Ok(Some("SAME_SETTING")),
        "ALTERNATIVE_VERSION" => Ok(Some("ALTERNATIVE_VERSION")),
        "ALTERNATIVE_SETTING" => Ok(Some("ALTERNATIVE_SETTING")),
        "CROSSOVER" => Ok(Some("CROSSOVER")),
        "CHARACTER" => Ok(Some("CHARACTER")),
        "OTHER" => Ok(Some("OTHER")),
        "ADAPTATION" => Ok(None),
        unknown => Err(UnknownRelationTypeError(unknown.to_owned())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn resolve_types(
        outgoing: &[(Provider, &str)],
        incoming: &[(Provider, &str)],
    ) -> (Option<String>, Option<String>) {
        let collect_relations = |relations: &[(Provider, &str)]| {
            relations
                .iter()
                .map(|(provider, relation_type)| (*provider, (*relation_type).to_owned()))
                .collect()
        };
        let (outgoing, incoming) = (collect_relations(outgoing), collect_relations(incoming));
        let resolved_types =
            resolve_pair_relation_types(&outgoing, &incoming).expect("known relation types");
        let (type_back, type_forth) =
            resolve_pair_relation_types(&incoming, &outgoing).expect("known relation types");
        if outgoing != incoming {
            assert_eq!(
                (type_forth, type_back),
                resolved_types,
                "the pair reads the same from either work"
            );
        }
        resolved_types
    }

    fn build_types(outgoing_type: &str, incoming_type: &str) -> (Option<String>, Option<String>) {
        (
            Some(outgoing_type.to_owned()),
            Some(incoming_type.to_owned()),
        )
    }

    #[test]
    fn resolve_pair_relation_types_prefers_specific_then_general_then_other() {
        assert_eq!(
            resolve_types(
                &[
                    (Provider::Mal, "OTHER"),
                    (Provider::Mal, "SAME_FRANCHISE"),
                    (Provider::Kitsu, "SIDE_STORY"),
                ],
                &[]
            ),
            build_types("SIDE_STORY", "PARENT_STORY"),
            "a specific type from the least trusted provider beats a general one"
        );
        assert_eq!(
            resolve_types(
                &[(Provider::Mal, "OTHER")],
                &[(Provider::Kitsu, "SAME_FRANCHISE")]
            ),
            build_types("SAME_FRANCHISE", "SAME_FRANCHISE")
        );
        assert_eq!(
            resolve_types(&[(Provider::Mal, "OTHER")], &[(Provider::Kitsu, "SEQUEL")]),
            build_types("PREQUEL", "SEQUEL"),
            "the other work's specific type replaces OTHER with its inverse"
        );
    }

    #[test]
    fn resolve_pair_relation_types_same_tier_prefers_trusted_provider_on_either_page() {
        assert_eq!(
            resolve_types(
                &[
                    (Provider::AnimePlanet, "SIDE_STORY"),
                    (Provider::AniList, "SUMMARY"),
                    (Provider::Kitsu, "SEQUEL"),
                ],
                &[]
            ),
            build_types("SUMMARY", "FULL_STORY")
        );
        assert_eq!(
            resolve_types(
                &[
                    (Provider::AniList, "SIDE_STORY"),
                    (Provider::AnimePlanet, "SIDE_STORY"),
                    (Provider::AniSearch, "SIDE_STORY"),
                ],
                &[(Provider::Mal, "PREQUEL")]
            ),
            build_types("SEQUEL", "PREQUEL"),
            "a trusted provider outranks a larger number of others"
        );
    }

    #[test]
    fn resolve_pair_relation_types_unlisted_provider_ranks_after_listed_ones() {
        for unlisted_provider in [Provider::Simkl, Provider::LiveChart, Provider::Syoboi] {
            assert_eq!(
                resolve_types(
                    &[(unlisted_provider, "PREQUEL"), (Provider::Kitsu, "SEQUEL")],
                    &[]
                ),
                build_types("SEQUEL", "PREQUEL"),
                "{unlisted_provider} must not outrank a listed provider"
            );
            assert_eq!(
                resolve_types(
                    &[(unlisted_provider, "PREQUEL"), (Provider::Kitsu, "OTHER")],
                    &[]
                ),
                build_types("PREQUEL", "SEQUEL"),
                "{unlisted_provider}'s specific type still beats OTHER"
            );
        }
    }

    #[test]
    fn resolve_pair_relation_types_parent_story_keeps_agreeing_type() {
        for agreeing_type in ["SIDE_STORY", "SPIN_OFF", "SUMMARY", "CHARACTER", "OTHER"] {
            assert_eq!(
                resolve_types(
                    &[(Provider::Mal, agreeing_type)],
                    &[(Provider::Mal, "PARENT_STORY")]
                ),
                build_types(agreeing_type, "PARENT_STORY")
            );
        }
        assert_eq!(
            resolve_types(
                &[
                    (Provider::Mal, "OTHER"),
                    (Provider::AniSearch, "SIDE_STORY"),
                    (Provider::AniList, "SPIN_OFF"),
                ],
                &[(Provider::Mal, "PARENT_STORY")]
            ),
            build_types("SPIN_OFF", "PARENT_STORY"),
            "the highest ranked of several agreeing types is kept"
        );
        assert_eq!(
            resolve_types(
                &[(Provider::Mal, "SAME_FRANCHISE")],
                &[(Provider::Mal, "PARENT_STORY")]
            ),
            build_types("SIDE_STORY", "PARENT_STORY")
        );
    }

    #[test]
    fn resolve_pair_relation_types_other_beside_another_type_is_never_kept() {
        for stated_type in ["SAME_FRANCHISE", "CROSSOVER"] {
            assert_eq!(
                resolve_types(
                    &[
                        (Provider::AnimePlanet, stated_type),
                        (Provider::Mal, "OTHER"),
                    ],
                    &[(Provider::AniList, "PARENT_STORY")]
                ),
                resolve_types(
                    &[(Provider::AnimePlanet, stated_type)],
                    &[(Provider::AniList, "PARENT_STORY")]
                ),
                "OTHER must not change what {stated_type} alone gives"
            );
        }
        assert_eq!(
            resolve_types(
                &[
                    (Provider::AnimePlanet, "SAME_FRANCHISE"),
                    (Provider::Mal, "OTHER"),
                ],
                &[(Provider::AniList, "PARENT_STORY")]
            ),
            build_types("SIDE_STORY", "PARENT_STORY")
        );
    }

    #[test]
    fn resolve_pair_relation_types_self_contradicting_provider_follows_majority() {
        assert_eq!(
            resolve_types(
                &[
                    (Provider::Mal, "ALTERNATIVE_VERSION"),
                    (Provider::AniList, "SIDE_STORY"),
                    (Provider::AniSearch, "SIDE_STORY"),
                ],
                &[
                    (Provider::Mal, "PARENT_STORY"),
                    (Provider::AniList, "PARENT_STORY"),
                ]
            ),
            build_types("SIDE_STORY", "PARENT_STORY")
        );
        assert_eq!(
            resolve_types(
                &[
                    (Provider::Mal, "ALTERNATIVE_VERSION"),
                    (Provider::AniList, "ALTERNATIVE_VERSION"),
                ],
                &[
                    (Provider::Mal, "ALTERNATIVE_SETTING"),
                    (Provider::AniList, "ALTERNATIVE_VERSION"),
                ]
            ),
            build_types("ALTERNATIVE_VERSION", "ALTERNATIVE_VERSION")
        );
        assert_eq!(
            resolve_types(
                &[(Provider::Mal, "SUMMARY"), (Provider::Mal, "SEQUEL")],
                &[]
            ),
            build_types("SEQUEL", "PREQUEL"),
            "an even split gives the first type in alphabetical order"
        );
    }

    #[test]
    fn resolve_pair_relation_types_same_directed_type_both_ways_gives_opposite_types() {
        assert_eq!(
            resolve_types(&[(Provider::Mal, "SEQUEL")], &[(Provider::Mal, "SEQUEL")]),
            build_types("SEQUEL", "PREQUEL")
        );
    }

    #[test]
    fn resolve_pair_relation_types_type_without_inverse_leaves_answering_side_alone() {
        assert_eq!(
            resolve_types(&[(Provider::Mal, "ADAPTATION")], &[]),
            (Some("ADAPTATION".to_owned()), None)
        );
        assert_eq!(
            resolve_types(
                &[(Provider::Mal, "ADAPTATION")],
                &[(Provider::AniList, "OTHER"), (Provider::Kitsu, "SEQUEL")]
            ),
            build_types("ADAPTATION", "SEQUEL")
        );
    }

    #[test]
    fn resolve_pair_relation_types_no_relation_gives_no_type() {
        assert_eq!(resolve_types(&[], &[]), (None, None));
    }

    #[test]
    fn resolve_pair_relation_types_unknown_type_is_refused_by_name() {
        let unknown_relation = BTreeSet::from([(Provider::Mal, "REMAKE".to_owned())]);
        let known_relation = BTreeSet::from([(Provider::Mal, "SEQUEL".to_owned())]);
        for (outgoing, incoming) in [
            (&unknown_relation, &BTreeSet::new()),
            (&known_relation, &unknown_relation),
        ] {
            assert!(
                resolve_pair_relation_types(outgoing, incoming)
                    .is_err_and(|err| err.to_string().contains("REMAKE"))
            );
        }
    }

    #[test]
    fn rank_relation_provider_follows_priority_list_without_gaps() {
        let ranks: Vec<usize> = RELATION_PROVIDER_PRIORITY
            .into_iter()
            .map(rank_relation_provider)
            .collect();
        assert_eq!(
            ranks,
            (0..RELATION_PROVIDER_PRIORITY.len()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn invert_anime_relation_type_matches_design_rules() {
        assert_eq!(
            invert_anime_relation_type("SEQUEL").ok(),
            Some(Some("PREQUEL"))
        );
        assert_eq!(
            invert_anime_relation_type("PREQUEL").ok(),
            Some(Some("SEQUEL"))
        );
        assert_eq!(
            invert_anime_relation_type("SPIN_OFF").ok(),
            Some(Some("PARENT_STORY"))
        );
        assert_eq!(
            invert_anime_relation_type("SIDE_STORY").ok(),
            Some(Some("PARENT_STORY"))
        );
        assert_eq!(
            invert_anime_relation_type("PARENT_STORY").ok(),
            Some(Some("SIDE_STORY"))
        );
        assert_eq!(
            invert_anime_relation_type("SUMMARY").ok(),
            Some(Some("FULL_STORY"))
        );
        assert_eq!(
            invert_anime_relation_type("FULL_STORY").ok(),
            Some(Some("SUMMARY"))
        );
        assert_eq!(
            invert_anime_relation_type("SAME_FRANCHISE").ok(),
            Some(Some("SAME_FRANCHISE"))
        );
        assert_eq!(
            invert_anime_relation_type("SAME_SETTING").ok(),
            Some(Some("SAME_SETTING"))
        );
        assert_eq!(
            invert_anime_relation_type("ALTERNATIVE_VERSION").ok(),
            Some(Some("ALTERNATIVE_VERSION"))
        );
        assert_eq!(
            invert_anime_relation_type("ALTERNATIVE_SETTING").ok(),
            Some(Some("ALTERNATIVE_SETTING"))
        );
        assert_eq!(
            invert_anime_relation_type("CROSSOVER").ok(),
            Some(Some("CROSSOVER"))
        );
        assert_eq!(invert_anime_relation_type("ADAPTATION").ok(), Some(None));
        assert_eq!(
            invert_anime_relation_type("CHARACTER").ok(),
            Some(Some("CHARACTER"))
        );
        assert_eq!(
            invert_anime_relation_type("OTHER").ok(),
            Some(Some("OTHER"))
        );
        assert!(invert_anime_relation_type("INVALID").is_err());
    }

    #[sqlx::test(migrations = "./migrations")]
    async fn graph_edge_shape_lists_relations_inverses_company_roles_and_fixed_links_both_ways(
        pool: sqlx::PgPool,
    ) {
        let edge_shapes: BTreeSet<(String, String, String)> =
            sqlx::query_as("SELECT edge_type, from_node_type, to_node_type FROM graph_edge_shape")
                .fetch_all(&pool)
                .await
                .expect("read the edge shapes")
                .into_iter()
                .collect();
        let relation_types: Vec<String> =
            sqlx::query_scalar("SELECT value FROM anime_relation_type")
                .fetch_all(&pool)
                .await
                .expect("read the relation types");
        let company_roles: Vec<String> = sqlx::query_scalar("SELECT value FROM company_role")
            .fetch_all(&pool)
            .await
            .expect("read the company roles");

        let shape = |edge_type: &str, from_node_type: &str, to_node_type: &str| {
            (
                edge_type.to_owned(),
                from_node_type.to_owned(),
                to_node_type.to_owned(),
            )
        };
        let mut expected_shapes = BTreeSet::new();
        for relation_type in &relation_types {
            let inverse = invert_anime_relation_type(relation_type)
                .expect("every stored relation type has an inversion rule");
            expected_shapes.insert(shape(relation_type, "anime", "anime"));
            expected_shapes.extend(inverse.map(|inverse| shape(inverse, "anime", "anime")));
        }
        for role in &company_roles {
            expected_shapes.insert(shape(role, "anime", "company"));
            expected_shapes.insert(shape(role, "company", "anime"));
        }
        expected_shapes.extend([
            shape("FEATURES", "anime", "character"),
            shape("APPEARS_IN", "character", "anime"),
            shape("ADAPTED_FROM", "anime", "source_material"),
            shape("WAS_ADAPTED_TO", "source_material", "anime"),
        ]);

        assert_eq!(edge_shapes, expected_shapes);
    }
}

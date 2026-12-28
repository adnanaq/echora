//! Persistence helpers for work names, classification, themes, and images.

use std::collections::{BTreeMap, HashMap};

use sqlx::{Postgres, Transaction};
use uuid::Uuid;

use crate::defined_term::{
    DefinedTermInput, DefinedTermTable, build_defined_term_columns, upsert_defined_terms,
    validate_defined_terms,
};
use crate::error::Error;

/// Localized title entry stored in `anime_title`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeTitleInput {
    /// BCP 47 language code (for example `"en"` or `"ja"`).
    pub language: String,
    /// Localized work title in that language.
    pub title: String,
}

/// Theme entry, linked to the work in `anime_theme` and described once in `theme`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeThemeInput {
    /// The theme's key, name and rank.
    pub defined_term: DefinedTermInput,
    /// Optional theme description, shared by every work with the theme.
    pub description: Option<String>,
}

/// Image URL entry stored in `anime_image`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnimeImageInput {
    /// Canonical `anime_image_type` lookup value (`"cover"`, `"poster"`, or `"banner"`).
    pub image_type: String,
    /// Image URL.
    pub url: String,
}

/// Work names, classification lists, themes, and images saved with a work.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AnimeDetailsInput {
    /// Localized titles keyed by BCP 47 language code.
    pub titles: Vec<AnimeTitleInput>,
    /// Alternative titles and synonyms.
    pub synonyms: Vec<String>,
    /// Genres, each linked by key to its row in `genre`.
    pub genres: Vec<DefinedTermInput>,
    /// Tags, each linked by key to its row in `tag`.
    pub tags: Vec<DefinedTermInput>,
    /// Target demographics, each linked by key to its row in `demographic`.
    pub demographics: Vec<DefinedTermInput>,
    /// Content warnings, each linked by key to its row in `content_warning`.
    pub content_warnings: Vec<DefinedTermInput>,
    /// Work themes with optional descriptions, each linked by key to its row in `theme`.
    pub themes: Vec<AnimeThemeInput>,
    /// Cover, poster, and banner image URLs, the best of each type first.
    pub images: Vec<AnimeImageInput>,
}

/// Validates localized titles, classification lists, themes, and images.
///
/// # Errors
///
/// Returns an invalid-argument error when any required string is blank,
/// duplicate title languages exist, or an image type is unrecognized.
pub(crate) fn validate_anime_details(details: &AnimeDetailsInput) -> Result<(), Error> {
    for title_entry in &details.titles {
        if title_entry.language.trim().is_empty() || title_entry.title.trim().is_empty() {
            return Err(Error::invalid_argument(
                "anime_title entries require non-empty language and title",
            ));
        }
    }

    validate_non_empty_names(&details.synonyms, "synonym")?;
    validate_defined_terms(&details.genres, "genre")?;
    validate_defined_terms(&details.tags, "tag")?;
    validate_defined_terms(&details.demographics, "demographic")?;
    validate_defined_terms(&details.content_warnings, "content_warning")?;

    validate_defined_terms(
        details.themes.iter().map(|theme| &theme.defined_term),
        "theme",
    )?;

    for image_entry in &details.images {
        if !matches!(
            image_entry.image_type.as_str(),
            "cover" | "poster" | "banner"
        ) {
            return Err(Error::invalid_argument(format!(
                "unknown anime_image_type {:?}",
                image_entry.image_type
            )));
        }
        if image_entry.url.trim().is_empty() {
            return Err(Error::invalid_argument(
                "anime_image entries require a non-empty url",
            ));
        }
    }

    Ok(())
}

/// Checks that every name in `names` has text.
///
/// # Errors
///
/// Returns an invalid-argument error naming `field_name` when a name is blank.
fn validate_non_empty_names(names: &[String], field_name: &str) -> Result<(), Error> {
    if names.iter().any(|name| name.trim().is_empty()) {
        return Err(Error::invalid_argument(format!(
            "{field_name} entries must be non-empty"
        )));
    }
    Ok(())
}

/// Adds or relabels the shared words a work's details use: genres, tags, demographics, content warnings and themes.
///
/// A word new to its table is added with the spelling the merge kept; a stored word takes
/// the new spelling only when its rank is lower. Each table is written in sorted key order,
/// and the save calls this before it locks the work's row, so two saves at once take every
/// lock in the same order and cannot deadlock.
///
/// # Errors
///
/// Returns a database error when an upsert fails.
pub(crate) async fn upsert_shared_detail_rows(
    tx: &mut Transaction<'_, Postgres>,
    details: &AnimeDetailsInput,
) -> Result<(), Error> {
    for (term_table, defined_terms) in [
        (DefinedTermTable::Genre, &details.genres),
        (DefinedTermTable::Tag, &details.tags),
        (DefinedTermTable::Demographic, &details.demographics),
        (DefinedTermTable::ContentWarning, &details.content_warnings),
    ] {
        upsert_defined_terms(tx, term_table, &build_defined_term_columns(defined_terms)).await?;
    }
    upsert_shared_themes(tx, &details.themes).await
}

/// Syncs every detail table of `anime_id` in place within an open transaction.
///
/// Each table writes only the rows that differ from what the merge lists.
///
/// The save has already added every shared row these reference, with
/// [`upsert_shared_detail_rows`].
///
/// # Errors
///
/// Returns a database error when a statement fails.
pub(crate) async fn sync_anime_details(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    details: &AnimeDetailsInput,
) -> Result<(), Error> {
    sync_anime_titles(tx, anime_id, &details.titles).await?;
    sync_anime_synonyms(tx, anime_id, &sort_unique_strings(&details.synonyms)).await?;
    sync_anime_genres(
        tx,
        anime_id,
        &sort_unique_strings(details.genres.iter().map(|genre| &genre.key)),
    )
    .await?;
    sync_anime_tags(
        tx,
        anime_id,
        &sort_unique_strings(details.tags.iter().map(|tag| &tag.key)),
    )
    .await?;
    sync_anime_demographics(
        tx,
        anime_id,
        &sort_unique_strings(
            details
                .demographics
                .iter()
                .map(|demographic| &demographic.key),
        ),
    )
    .await?;
    sync_anime_content_warnings(
        tx,
        anime_id,
        &sort_unique_strings(
            details
                .content_warnings
                .iter()
                .map(|content_warning| &content_warning.key),
        ),
    )
    .await?;
    sync_anime_themes(
        tx,
        anime_id,
        &sort_unique_strings(details.themes.iter().map(|theme| &theme.defined_term.key)),
    )
    .await?;
    sync_anime_images(tx, anime_id, &details.images).await?;

    Ok(())
}

/// Returns the distinct values of `values` in sorted order, ready for an `UNNEST` insert.
pub(crate) fn sort_unique_strings<'values>(
    values: impl IntoIterator<Item = &'values String>,
) -> Vec<&'values str> {
    let mut unique_values: Vec<&str> = values.into_iter().map(String::as_str).collect();
    unique_values.sort_unstable();
    unique_values.dedup();
    unique_values
}

/// Syncs a work's localized titles in place.
///
/// One statement deletes the languages the merge no longer lists, inserts new ones and
/// updates a title only when it differs, so an unchanged title keeps its row.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_titles(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    titles: &[AnimeTitleInput],
) -> Result<(), Error> {
    let titles_by_language: BTreeMap<&str, &str> = titles
        .iter()
        .map(|entry| (entry.language.as_str(), entry.title.as_str()))
        .collect();
    let languages: Vec<&str> = titles_by_language.keys().copied().collect();
    let title_values: Vec<&str> = titles_by_language.values().copied().collect();
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM anime_title WHERE anime_id = $1 AND language <> ALL($2::text[])
         )
         INSERT INTO anime_title AS stored (anime_id, language, title)
         SELECT $1, language, title FROM UNNEST($2::text[], $3::text[]) AS entry(language, title)
         ON CONFLICT (anime_id, language) DO UPDATE SET title = excluded.title
           WHERE stored.title IS DISTINCT FROM excluded.title",
        anime_id,
        &languages as &[&str],
        &title_values as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a work's synonyms in place.
///
/// One statement deletes the synonyms the merge no longer lists and inserts new ones, so an
/// unchanged synonym keeps its row.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_synonyms(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    synonyms: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM anime_synonym WHERE anime_id = $1 AND synonym <> ALL($2::text[])
         )
         INSERT INTO anime_synonym (anime_id, synonym)
         SELECT $1, synonym FROM UNNEST($2::text[]) AS entry(synonym)
         ON CONFLICT DO NOTHING",
        anime_id,
        synonyms as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a work's genre links in place.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_genres(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    genres: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM anime_genre WHERE anime_id = $1 AND genre_key <> ALL($2::text[])
         )
         INSERT INTO anime_genre (anime_id, genre_key)
         SELECT $1, key FROM UNNEST($2::text[]) AS entry(key)
         ON CONFLICT DO NOTHING",
        anime_id,
        genres as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a work's tag links in place.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_tags(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    tags: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM anime_tag WHERE anime_id = $1 AND tag_key <> ALL($2::text[])
         )
         INSERT INTO anime_tag (anime_id, tag_key)
         SELECT $1, key FROM UNNEST($2::text[]) AS entry(key)
         ON CONFLICT DO NOTHING",
        anime_id,
        tags as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a work's demographic links in place.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_demographics(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    demographics: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM anime_demographic
             WHERE anime_id = $1 AND demographic_key <> ALL($2::text[])
         )
         INSERT INTO anime_demographic (anime_id, demographic_key)
         SELECT $1, key FROM UNNEST($2::text[]) AS entry(key)
         ON CONFLICT DO NOTHING",
        anime_id,
        demographics as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a work's content warning links in place.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_content_warnings(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    content_warnings: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM anime_content_warning
             WHERE anime_id = $1 AND content_warning_key <> ALL($2::text[])
         )
         INSERT INTO anime_content_warning (anime_id, content_warning_key)
         SELECT $1, key FROM UNNEST($2::text[]) AS entry(key)
         ON CONFLICT DO NOTHING",
        anime_id,
        content_warnings as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Adds new themes to the shared `theme` table and updates the stored ones a save improves.
///
/// - A lower-ranked spelling replaces a stored name, as for the other defined terms.
/// - A description describes the theme, not the work, so it is stored once per key. A save
///   that brings one fills or replaces it, and a save without one keeps the stored one.
///   When a list repeats a key, its first description counts.
///
/// New themes are written in key order and the rows to update are locked in key order by the
/// same statement, so two saves sharing themes cannot deadlock. A theme a concurrent save
/// adds after this statement starts keeps that save's values until a later save.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn upsert_shared_themes(
    tx: &mut Transaction<'_, Postgres>,
    themes: &[AnimeThemeInput],
) -> Result<(), Error> {
    if themes.is_empty() {
        return Ok(());
    }
    let term_columns = build_defined_term_columns(themes.iter().map(|theme| &theme.defined_term));
    let mut description_by_key: HashMap<&str, &str> = HashMap::with_capacity(themes.len());
    for theme in themes {
        if let Some(description) = &theme.description {
            description_by_key
                .entry(&theme.defined_term.key)
                .or_insert(description);
        }
    }
    let descriptions: Vec<Option<&str>> = term_columns
        .keys
        .iter()
        .map(|theme_key| description_by_key.get(theme_key).copied())
        .collect();
    sqlx::query!(
        "WITH proposed AS (
             SELECT * FROM UNNEST($1::text[], $2::text[], $3::int2[], $4::text[])
                 AS entry(key, name, provider_rank, description)
         ),
         inserted AS (
             INSERT INTO theme (key, name, provider_rank, description)
             SELECT key, name, provider_rank, description FROM proposed ORDER BY key
             ON CONFLICT (key) DO NOTHING
         ),
         improved AS (
             SELECT stored.key FROM theme AS stored JOIN proposed ON proposed.key = stored.key
             WHERE proposed.provider_rank < stored.provider_rank
                OR (proposed.description IS NOT NULL
                    AND proposed.description IS DISTINCT FROM stored.description)
             ORDER BY stored.key
             FOR NO KEY UPDATE OF stored
         )
         UPDATE theme AS stored
         SET name = CASE WHEN proposed.provider_rank < stored.provider_rank
                         THEN proposed.name ELSE stored.name END,
             provider_rank = LEAST(proposed.provider_rank, stored.provider_rank),
             description = COALESCE(proposed.description, stored.description)
         FROM proposed JOIN improved ON improved.key = proposed.key
         WHERE stored.key = proposed.key",
        &term_columns.keys as &[&str],
        &term_columns.names as &[&str],
        &term_columns.provider_ranks,
        &descriptions as &[Option<&str>],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a work's theme links in place.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_themes(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    themes: &[&str],
) -> Result<(), Error> {
    sqlx::query!(
        "WITH removed AS (
             DELETE FROM anime_theme WHERE anime_id = $1 AND theme_key <> ALL($2::text[])
         )
         INSERT INTO anime_theme (anime_id, theme_key)
         SELECT $1, key FROM UNNEST($2::text[]) AS entry(key)
         ON CONFLICT DO NOTHING",
        anime_id,
        themes as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Syncs a work's cover, poster and banner images in place, in the order listed.
///
/// An image is its type and URL together. One statement deletes the pairs the merge no
/// longer lists, inserts new ones and updates a position only when it differs. Each type is
/// numbered from 1, and a URL listed twice keeps its first place.
///
/// # Errors
///
/// Returns a database error when the statement fails.
async fn sync_anime_images(
    tx: &mut Transaction<'_, Postgres>,
    anime_id: Uuid,
    images: &[AnimeImageInput],
) -> Result<(), Error> {
    let (image_types, urls): (Vec<&str>, Vec<&str>) = images
        .iter()
        .map(|entry| (entry.image_type.as_str(), entry.url.as_str()))
        .unzip();
    sqlx::query!(
        "WITH listed AS (
             SELECT image_type, source,
                    (row_number() OVER (PARTITION BY image_type ORDER BY min(list_number)))::int2
                        AS position
             FROM UNNEST($2::text[], $3::text[]) WITH ORDINALITY
                 AS entry(image_type, source, list_number)
             GROUP BY image_type, source
         ),
         removed AS (
             DELETE FROM anime_image stored
             WHERE stored.anime_id = $1
               AND NOT EXISTS (
                   SELECT 1 FROM listed
                   WHERE listed.image_type = stored.image_type AND listed.source = stored.source
               )
         )
         INSERT INTO anime_image AS stored (anime_id, image_type, source, position)
         SELECT $1, image_type, source, position FROM listed
         ON CONFLICT (anime_id, image_type, source) DO UPDATE SET position = excluded.position
           WHERE stored.position <> excluded.position",
        anime_id,
        &image_types as &[&str],
        &urls as &[&str],
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::defined_term::build_test_defined_term;
    use sqlx::PgPool;

    #[test]
    fn validate_anime_details_checks_all_fields() {
        let valid = AnimeDetailsInput {
            titles: vec![
                AnimeTitleInput {
                    language: "en".to_owned(),
                    title: "Cowboy Bebop".to_owned(),
                },
                AnimeTitleInput {
                    language: "ja".to_owned(),
                    title: "カウボーイビバップ".to_owned(),
                },
            ],
            synonyms: vec!["Bebop".to_owned()],
            genres: vec![
                build_test_defined_term("action", "Action", 1),
                build_test_defined_term("scifi", "Sci-Fi", 1),
            ],
            tags: vec![build_test_defined_term("space", "Space", 2)],
            demographics: vec![build_test_defined_term("seinen", "Seinen", 1)],
            content_warnings: vec![build_test_defined_term("violence", "Violence", 2)],
            themes: vec![AnimeThemeInput {
                defined_term: build_test_defined_term("spacewestern", "Space Western", 1),
                description: Some("Jazz and bounty hunting.".to_owned()),
            }],
            images: vec![
                AnimeImageInput {
                    image_type: "cover".to_owned(),
                    url: "https://example.com/cover.jpg".to_owned(),
                },
                AnimeImageInput {
                    image_type: "poster".to_owned(),
                    url: "https://example.com/poster.jpg".to_owned(),
                },
                AnimeImageInput {
                    image_type: "banner".to_owned(),
                    url: "https://example.com/banner.jpg".to_owned(),
                },
            ],
        };
        assert!(validate_anime_details(&valid).is_ok());

        let mut blank_lang = valid.clone();
        blank_lang.titles[0].language = "  ".to_owned();
        assert!(matches!(validate_anime_details(&blank_lang), Err(e) if e.is_invalid_argument()));

        let mut blank_title = valid.clone();
        blank_title.titles[0].title = String::new();
        assert!(matches!(validate_anime_details(&blank_title), Err(e) if e.is_invalid_argument()));

        for mutate in [
            |details: &mut AnimeDetailsInput| details.synonyms = vec![" ".to_owned()],
            |details: &mut AnimeDetailsInput| {
                details.genres = vec![build_test_defined_term("", "Action", 1)];
            },
            |details: &mut AnimeDetailsInput| {
                details.tags = vec![build_test_defined_term("space", "\t", 2)];
            },
            |details: &mut AnimeDetailsInput| {
                details.demographics = vec![build_test_defined_term("seinen", "Seinen", 0)];
            },
            |details: &mut AnimeDetailsInput| {
                details.content_warnings = vec![build_test_defined_term(" ", "Violence", 2)];
            },
        ] {
            let mut bad = valid.clone();
            mutate(&mut bad);
            assert!(matches!(validate_anime_details(&bad), Err(e) if e.is_invalid_argument()));
        }

        let mut blank_theme = valid.clone();
        blank_theme.themes[0].defined_term.name = " ".to_owned();
        assert!(matches!(validate_anime_details(&blank_theme), Err(e) if e.is_invalid_argument()));

        let mut keyless_theme = valid.clone();
        keyless_theme.themes[0].defined_term.key = " ".to_owned();
        assert!(
            matches!(validate_anime_details(&keyless_theme), Err(e) if e.is_invalid_argument())
        );

        let mut bad_image_type = valid.clone();
        bad_image_type.images[0].image_type = "thumbnail".to_owned();
        assert!(matches!(
            validate_anime_details(&bad_image_type),
            Err(e) if e.is_invalid_argument()
        ));

        let mut blank_image_url = valid;
        blank_image_url.images[0].url = "   ".to_owned();
        assert!(matches!(
            validate_anime_details(&blank_image_url),
            Err(e) if e.is_invalid_argument()
        ));
    }

    #[test]
    fn sort_unique_strings_deduplicates_and_sorts() {
        let input = vec![
            "Sci-Fi".to_owned(),
            "Action".to_owned(),
            "Sci-Fi".to_owned(),
            "Drama".to_owned(),
        ];
        assert_eq!(sort_unique_strings(&input), ["Action", "Drama", "Sci-Fi"]);
    }

    #[sqlx::test]
    async fn sync_anime_details_inserts_and_replaces_all_tables(pool: PgPool) {
        let anime_id = Uuid::now_v7();
        sqlx::query!(
            "INSERT INTO anime (id, title, type, status, rating)
             VALUES ($1, 'Cowboy Bebop', 'TV', 'FINISHED', 'R - 17+ (violence & profanity)')",
            anime_id,
        )
        .execute(&pool)
        .await
        .unwrap();

        let populated = AnimeDetailsInput {
            titles: vec![
                AnimeTitleInput {
                    language: "en".to_owned(),
                    title: "Cowboy Bebop".to_owned(),
                },
                AnimeTitleInput {
                    language: "ja".to_owned(),
                    title: "カウボーイビバップ".to_owned(),
                },
            ],
            synonyms: vec!["Bebop".to_owned(), "Bebop".to_owned()],
            genres: vec![
                build_test_defined_term("scifi", "Sci-Fi", 1),
                build_test_defined_term("action", "Action", 1),
                build_test_defined_term("scifi", "Sci Fi", 4),
            ],
            tags: vec![build_test_defined_term("space", "Space", 2)],
            demographics: vec![build_test_defined_term("seinen", "Seinen", 1)],
            content_warnings: vec![build_test_defined_term("violence", "Violence", 2)],
            themes: vec![AnimeThemeInput {
                defined_term: build_test_defined_term("bountyhunter", "Bounty Hunters", 1),
                description: Some("2071 solar system.".to_owned()),
            }],
            images: vec![
                AnimeImageInput {
                    image_type: "cover".to_owned(),
                    url: "https://example.com/cover.jpg".to_owned(),
                },
                AnimeImageInput {
                    image_type: "cover".to_owned(),
                    url: "https://example.com/cover.jpg".to_owned(),
                },
            ],
        };

        let mut tx = pool.begin().await.unwrap();
        upsert_shared_detail_rows(&mut tx, &populated)
            .await
            .unwrap();
        sync_anime_details(&mut tx, anime_id, &populated)
            .await
            .unwrap();
        tx.commit().await.unwrap();

        let title_count = sqlx::query_scalar!(
            "SELECT COUNT(*) FROM anime_title WHERE anime_id = $1",
            anime_id
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(title_count, Some(2));

        let genres = sqlx::query!(
            "SELECT genre.key, genre.name, genre.provider_rank
             FROM anime_genre JOIN genre ON genre.key = anime_genre.genre_key
             WHERE anime_genre.anime_id = $1 ORDER BY genre.key",
            anime_id
        )
        .fetch_all(&pool)
        .await
        .unwrap()
        .into_iter()
        .map(|row| (row.key, row.name, row.provider_rank))
        .collect::<Vec<_>>();
        assert_eq!(
            genres,
            vec![
                ("action".to_owned(), "Action".to_owned(), 1),
                ("scifi".to_owned(), "Sci-Fi".to_owned(), 1),
            ]
        );

        let image_count = sqlx::query_scalar!(
            "SELECT COUNT(*) FROM anime_image WHERE anime_id = $1",
            anime_id
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(image_count, Some(1));

        let mut tx = pool.begin().await.unwrap();
        sync_anime_details(&mut tx, anime_id, &AnimeDetailsInput::default())
            .await
            .unwrap();
        tx.commit().await.unwrap();

        let remaining_genres = sqlx::query_scalar!(
            "SELECT COUNT(*) FROM anime_genre WHERE anime_id = $1",
            anime_id
        )
        .fetch_one(&pool)
        .await
        .unwrap();
        assert_eq!(remaining_genres, Some(0));
    }

    async fn read_term_labels(pool: &PgPool) -> Vec<(String, String, i16)> {
        let mut term_labels = Vec::new();
        for term_table in ["genre", "tag", "demographic", "content_warning"] {
            let table_labels: Vec<(String, String, i16)> = sqlx::query_as(sqlx::AssertSqlSafe(
                format!("SELECT key, name, provider_rank FROM {term_table} ORDER BY key"),
            ))
            .fetch_all(pool)
            .await
            .unwrap();
            term_labels.extend(table_labels);
        }
        term_labels
    }

    #[sqlx::test]
    async fn upsert_shared_detail_rows_term_relabeled_only_by_lower_rank(pool: PgPool) {
        let build_details_with_spelling = |name: &str, provider_rank: i16| {
            let defined_term = build_test_defined_term("superpower", name, provider_rank);
            AnimeDetailsInput {
                genres: vec![defined_term.clone()],
                tags: vec![defined_term.clone()],
                demographics: vec![defined_term.clone()],
                content_warnings: vec![defined_term],
                ..AnimeDetailsInput::default()
            }
        };

        for (name, provider_rank, expected_label, expected_rank) in [
            ("Superpower", 6, "Superpower", 6),
            ("Superpowers", 2, "Superpowers", 2),
            ("super power", 103, "Superpowers", 2),
            ("Super Power", 2, "Superpowers", 2),
            ("Super Power", 1, "Super Power", 1),
        ] {
            let mut tx = pool.begin().await.unwrap();
            upsert_shared_detail_rows(&mut tx, &build_details_with_spelling(name, provider_rank))
                .await
                .unwrap();
            tx.commit().await.unwrap();

            assert_eq!(
                read_term_labels(&pool).await,
                vec![
                    (
                        "superpower".to_owned(),
                        expected_label.to_owned(),
                        expected_rank
                    );
                    4
                ],
                "after saving {name:?} with rank {provider_rank}"
            );
        }
    }
}

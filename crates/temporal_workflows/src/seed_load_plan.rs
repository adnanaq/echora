//! Reads the cleaned seed and decides the seed load's plan, without any I/O.
//!
//! [`build_seed_load_plan`] compares the seed's lines with the stored page links and lists the
//! changes that make PostgreSQL match the seed. The decision depends on the lines' contents
//! and the stored links only, never on the order of lines, so a reordered seed gives the
//! same plan. Each line is decided this way:
//!
//! - **Which work a line is.** Each stored work goes to at most one line: the line listing
//!   most of its source pages, ties going to the line whose smallest source page key sorts
//!   first, then to the smaller work ID. A line left without a stored work is a new work.
//! - **New pages.** A page of the line no work holds in the line's role is linked to the
//!   line's work, a source and a partial source alike.
//! - **Moves.** A source page held by another work moves to the line's work. A work the moves
//!   leave with no source page is deleted as merged into the work that took most of its pages.
//! - **Renames.** When the line's work holds another source page of a provider the line lists,
//!   and no line lists that page, the provider renamed it, and every link naming it follows
//!   to the new page. When a line lists the held page elsewhere, or the line's page is already
//!   another work's source, the held page becomes a partial source of the work instead.
//! - **Pages a line no longer lists** stay with their work.
//!
//! The plan lists creates, then relinks, then deletes, then refreshes. Relinks sharing a work
//! form one item, since a work holds one source page per provider and a move into it and out
//! of it must reach PostgreSQL in one request; items are ordered by their smallest page key.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt;

use echora_domain::{EntityType, PageKey, Provider};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};
use uuid::Uuid;

use crate::seed_load_types::{
    AnimePageOwner, NewAnime, PageMove, PageRename, SeedLine, SeedLoadPlanItem,
};

/// Reports a cleaned seed or plan the load refuses.
///
/// `Display` names the file, the line and the value refused, so an operator can find it
/// without reading code. Every case is permanent: retrying reads the same bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeedLoadError {
    kind: SeedLoadErrorKind,
    message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeedLoadErrorKind {
    HashMismatch,
    MalformedSeed,
    MalformedPlan,
    TruncatedPlan,
    PlanSerialization,
}

impl SeedLoadError {
    fn new(kind: SeedLoadErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// Creates a hash-mismatch error when a seed or plan changed since its hash or `ETag` was taken.
    pub(crate) fn hash_mismatch(message: impl Into<String>) -> Self {
        Self::new(SeedLoadErrorKind::HashMismatch, message)
    }

    /// Consumes this error and returns its formatted diagnostic message.
    pub(crate) fn into_message(self) -> String {
        self.message
    }

    /// Returns whether the seed or plan file did not match the expected hash or `ETag`.
    #[must_use]
    pub const fn is_hash_mismatch(&self) -> bool {
        matches!(self.kind, SeedLoadErrorKind::HashMismatch)
    }

    /// Returns whether a cleaned seed line failed schema or domain validation.
    #[must_use]
    pub const fn is_malformed_seed(&self) -> bool {
        matches!(self.kind, SeedLoadErrorKind::MalformedSeed)
    }

    /// Returns whether a plan file line could not be decoded as a [`SeedLoadPlanItem`].
    #[must_use]
    pub const fn is_malformed_plan(&self) -> bool {
        matches!(self.kind, SeedLoadErrorKind::MalformedPlan)
    }

    /// Returns whether the plan file ended before the requested item range completed.
    #[must_use]
    pub const fn is_truncated_plan(&self) -> bool {
        matches!(self.kind, SeedLoadErrorKind::TruncatedPlan)
    }

    /// Returns whether serializing a plan item failed.
    #[must_use]
    pub const fn is_plan_serialization(&self) -> bool {
        matches!(self.kind, SeedLoadErrorKind::PlanSerialization)
    }
}

impl fmt::Display for SeedLoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for SeedLoadError {}

/// One cleaned seed line as written, before its page keys are checked.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SeedLineFields {
    source_pages: Vec<String>,
    #[serde(default)]
    partial_source_pages: Vec<String>,
}

/// Computes the lowercase hex SHA-256 of `bytes`, as `sha256sum` prints it.
///
/// # Examples
///
/// ```
/// use temporal_workflows::compute_sha256_hex;
///
/// assert_eq!(
///     compute_sha256_hex(b""),
///     "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
/// );
/// ```
#[must_use]
pub fn compute_sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Checks that the file stored at `key` has the SHA-256 the load was given.
///
/// # Errors
///
/// Returns a [`SeedLoadError`] naming the key and both hashes when they differ, such as when
/// seed cleaning rewrote the file after the load started.
pub fn check_file_sha256(
    key: &str,
    bytes: &[u8],
    expected_sha256: &str,
) -> Result<(), SeedLoadError> {
    let actual_sha256 = compute_sha256_hex(bytes);
    if actual_sha256.eq_ignore_ascii_case(expected_sha256) {
        return Ok(());
    }
    Err(SeedLoadError::hash_mismatch(format!(
        "{key} has SHA-256 {actual_sha256}, but the load expects {expected_sha256}; the file \
         changed since its hash was taken, so start the load again with the current hash"
    )))
}

/// Reads every line of a cleaned seed and checks its page keys.
///
/// Blank lines are skipped. Every page must be a work page, a line lists at least one source
/// page and at most one source page per provider, no page twice, and no page is a source of
/// two lines. Seed cleaning writes files that pass these checks, so a failure means the file
/// was not written by it.
///
/// # Errors
///
/// Returns a [`SeedLoadError`] naming `seed_key`, the line number and the refused value.
pub fn read_seed_lines(seed_key: &str, seed_text: &str) -> Result<Vec<SeedLine>, SeedLoadError> {
    let mut seed_lines = Vec::new();
    let mut source_line_by_page: HashMap<PageKey, usize> = HashMap::new();
    for (line_index, line_text) in seed_text.lines().enumerate() {
        let line_number = line_index.saturating_add(1);
        if line_text.trim().is_empty() {
            continue;
        }
        let refuse_line = |reason: String| {
            SeedLoadError::new(
                SeedLoadErrorKind::MalformedSeed,
                format!("{seed_key} line {line_number}: {reason}"),
            )
        };
        let fields: SeedLineFields = serde_json::from_str(line_text).map_err(|err| {
            refuse_line(format!(
                "not a JSON object with source_pages and partial_source_pages: {err}"
            ))
        })?;
        let seed_line = SeedLine {
            source_pages: parse_page_keys(&fields.source_pages).map_err(&refuse_line)?,
            partial_source_pages: parse_page_keys(&fields.partial_source_pages)
                .map_err(&refuse_line)?,
        };
        check_seed_line(&seed_line).map_err(&refuse_line)?;
        for page_key in &seed_line.source_pages {
            if let Some(first_line_number) =
                source_line_by_page.insert(page_key.clone(), line_number)
            {
                return Err(refuse_line(format!(
                    "source page {page_key} is also a source page of line {first_line_number}; \
                     a page is the source of one work only"
                )));
            }
        }
        seed_lines.push(seed_line);
    }
    Ok(seed_lines)
}

/// Parses page key text of one line, refusing a non-work page.
fn parse_page_keys(page_key_texts: &[String]) -> Result<Vec<PageKey>, String> {
    page_key_texts
        .iter()
        .map(|page_key_text| {
            let page_key: PageKey = page_key_text
                .parse()
                .map_err(|err| format!("page key {page_key_text:?} refused: {err}"))?;
            if page_key.entity_type() != EntityType::Anime {
                return Err(format!(
                    "page {page_key} is an {} page, but a cleaned seed lists only work pages",
                    page_key.entity_type()
                ));
            }
            Ok(page_key)
        })
        .collect()
}

/// Checks one line names a source page, one source page per provider, and no page twice.
fn check_seed_line(seed_line: &SeedLine) -> Result<(), String> {
    if seed_line.source_pages.is_empty() {
        return Err("lists no source page; every work needs at least one".to_owned());
    }
    let mut source_page_by_provider: HashMap<Provider, &PageKey> = HashMap::new();
    for page_key in &seed_line.source_pages {
        if let Some(other_page) = source_page_by_provider.insert(page_key.provider(), page_key) {
            return Err(format!(
                "lists two {} source pages, {other_page} and {page_key}; a work has one source \
                 page per provider",
                page_key.provider()
            ));
        }
    }
    let mut listed_pages: HashSet<&PageKey> = HashSet::new();
    for page_key in seed_line
        .source_pages
        .iter()
        .chain(&seed_line.partial_source_pages)
    {
        if !listed_pages.insert(page_key) {
            return Err(format!("lists page {page_key} twice"));
        }
    }
    Ok(())
}

/// The stored links the plan starts from.
struct StoredLinks<'a> {
    source_owner_by_page: HashMap<&'a PageKey, Uuid>,
    partial_holders_by_page: HashMap<&'a PageKey, BTreeSet<Uuid>>,
    source_pages_by_work: BTreeMap<Uuid, BTreeSet<&'a PageKey>>,
    missing_or_dead_pages: HashSet<&'a PageKey>,
}

impl<'a> StoredLinks<'a> {
    fn new(page_owners: &'a [AnimePageOwner]) -> Self {
        let mut stored_links = Self {
            source_owner_by_page: HashMap::new(),
            partial_holders_by_page: HashMap::new(),
            source_pages_by_work: BTreeMap::new(),
            missing_or_dead_pages: HashSet::new(),
        };
        for page_owner in page_owners {
            if page_owner.is_missing_or_dead {
                stored_links
                    .missing_or_dead_pages
                    .insert(&page_owner.page_key);
            }
            if page_owner.is_partial_source {
                stored_links
                    .partial_holders_by_page
                    .entry(&page_owner.page_key)
                    .or_default()
                    .insert(page_owner.anime_id);
            } else {
                stored_links
                    .source_owner_by_page
                    .insert(&page_owner.page_key, page_owner.anime_id);
                stored_links
                    .source_pages_by_work
                    .entry(page_owner.anime_id)
                    .or_default()
                    .insert(&page_owner.page_key);
            }
        }
        stored_links
    }

    fn has_partial_link(&self, anime_id: Uuid, page_key: &PageKey) -> bool {
        self.partial_holders_by_page
            .get(page_key)
            .is_some_and(|holders| holders.contains(&anime_id))
    }
}

/// Every page the seed lists, as a source and in any role.
struct ListedPages<'a> {
    source_pages: HashSet<&'a PageKey>,
    all_pages: HashSet<&'a PageKey>,
}

impl<'a> ListedPages<'a> {
    fn new(seed_lines: &'a [SeedLine]) -> Self {
        Self {
            source_pages: seed_lines
                .iter()
                .flat_map(|seed_line| &seed_line.source_pages)
                .collect(),
            all_pages: seed_lines
                .iter()
                .flat_map(|seed_line| {
                    seed_line
                        .source_pages
                        .iter()
                        .chain(&seed_line.partial_source_pages)
                })
                .collect(),
        }
    }
}

/// The work a line becomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineWork {
    Stored(Uuid),
    New(Uuid),
}

impl LineWork {
    const fn get_anime_id(self) -> Uuid {
        match self {
            Self::Stored(anime_id) | Self::New(anime_id) => anime_id,
        }
    }
}

/// One relink operation, before relinks sharing a work are grouped into one request.
enum RelinkOperation {
    Move(PageMove),
    Rename(PageRename),
}

impl RelinkOperation {
    fn find_smallest_page_key(&self) -> &PageKey {
        match self {
            Self::Move(page_move) => &page_move.page_key,
            Self::Rename(page_rename) => {
                std::cmp::min(&page_rename.old_page_key, &page_rename.new_page_key)
            }
        }
    }
}

/// Everything the lines change, gathered before it is written out as plan items.
#[derive(Default)]
struct PlannedChanges {
    creates: Vec<SeedLoadPlanItem>,
    relinks: Vec<(RelinkOperation, Vec<Uuid>)>,
    /// Split works created atomically inside their `Relink` item because every source page moves
    /// from an existing work.
    relink_created_works: HashSet<Uuid>,
    changed_works: BTreeSet<Uuid>,
    new_works: BTreeSet<Uuid>,
    /// Source pages each stored work loses to another work, keyed by the work losing them.
    source_pages_lost: BTreeMap<Uuid, BTreeMap<Uuid, usize>>,
}

/// Decides the plan that makes PostgreSQL match `seed_lines`.
///
/// `page_owners` holds every stored link of every page the seed lists, as `FindEntitiesByPages`
/// returns them. `generate_anime_id` gives each new work its `UUIDv7`. The rules are in the
/// module documentation. A seed whose works are all stored as it says gives an empty plan.
///
/// # Examples
///
/// ```
/// use echora_domain::{EntityType, PageKey, Provider};
/// use temporal_workflows::{NewAnime, SeedLine, SeedLoadPlanItem, build_seed_load_plan};
/// use uuid::Uuid;
///
/// let mal_page = PageKey::new(Provider::Mal, EntityType::Anime, "1")?;
/// let seed_lines = [SeedLine { source_pages: vec![mal_page.clone()], partial_source_pages: vec![] }];
/// let new_anime_id = Uuid::now_v7();
/// let plan = build_seed_load_plan(&seed_lines, &[], || new_anime_id);
/// assert_eq!(
///     plan,
///     vec![
///         SeedLoadPlanItem::Create(NewAnime {
///             anime_id: new_anime_id,
///             source_pages: vec![mal_page],
///             partial_source_pages: vec![],
///         }),
///         SeedLoadPlanItem::Refresh { anime_id: new_anime_id, is_new_work: true },
///     ]
/// );
/// # Ok::<(), echora_domain::KeyError>(())
/// ```
#[must_use]
pub fn build_seed_load_plan(
    seed_lines: &[SeedLine],
    page_owners: &[AnimePageOwner],
    mut generate_anime_id: impl FnMut() -> Uuid,
) -> Vec<SeedLoadPlanItem> {
    let stored_links = StoredLinks::new(page_owners);
    let ordered_lines = order_lines(seed_lines);
    let line_works = assign_line_works(&ordered_lines, &stored_links, &mut generate_anime_id);
    let listed_pages = ListedPages::new(seed_lines);

    let mut planned_changes = PlannedChanges::default();
    for (seed_line, line_work) in ordered_lines.iter().zip(&line_works) {
        plan_line(
            seed_line,
            *line_work,
            &stored_links,
            &listed_pages,
            &mut planned_changes,
        );
    }
    write_plan_items(planned_changes, &stored_links)
}

/// Orders lines by their smallest source page key, so the plan never depends on file order.
fn order_lines(seed_lines: &[SeedLine]) -> Vec<&SeedLine> {
    let mut ordered_lines: Vec<&SeedLine> = seed_lines.iter().collect();
    ordered_lines.sort_by_key(|seed_line| seed_line.source_pages.iter().min());
    ordered_lines
}

/// Gives each line a stored work or a new one; each stored work goes to at most one line.
fn assign_line_works(
    ordered_lines: &[&SeedLine],
    stored_links: &StoredLinks<'_>,
    generate_anime_id: &mut impl FnMut() -> Uuid,
) -> Vec<LineWork> {
    let mut candidates: Vec<(usize, usize, Uuid)> = Vec::new();
    for (line_position, seed_line) in ordered_lines.iter().enumerate() {
        let mut held_counts: BTreeMap<Uuid, usize> = BTreeMap::new();
        for page_key in &seed_line.source_pages {
            if let Some(&owner_id) = stored_links.source_owner_by_page.get(page_key) {
                *held_counts.entry(owner_id).or_default() += 1;
            }
        }
        candidates.extend(
            held_counts
                .into_iter()
                .map(|(anime_id, held_count)| (held_count, line_position, anime_id)),
        );
    }
    // Most pages first; ties go to the earlier line in key order, then the smaller work ID.
    candidates.sort_by(|left, right| {
        right
            .0
            .cmp(&left.0)
            .then(left.1.cmp(&right.1))
            .then(left.2.cmp(&right.2))
    });

    let mut assigned_works: Vec<Option<Uuid>> = vec![None; ordered_lines.len()];
    let mut taken_works: HashSet<Uuid> = HashSet::new();
    for (_, line_position, anime_id) in candidates {
        if assigned_works[line_position].is_none() && taken_works.insert(anime_id) {
            assigned_works[line_position] = Some(anime_id);
        }
    }
    assigned_works
        .into_iter()
        .map(|assigned_work| {
            assigned_work.map_or_else(|| LineWork::New(generate_anime_id()), LineWork::Stored)
        })
        .collect()
}

/// Plans creation for a new line, either through `CreateAnime` or atomically inside `RelinkPages`.
fn plan_new_line_creation(
    seed_line: &SeedLine,
    new_anime_id: Uuid,
    stored_links: &StoredLinks<'_>,
    planned_changes: &mut PlannedChanges,
) {
    planned_changes.new_works.insert(new_anime_id);
    let unowned_source_pages: Vec<PageKey> = seed_line
        .source_pages
        .iter()
        .filter(|page_key| !stored_links.source_owner_by_page.contains_key(page_key))
        .cloned()
        .collect();
    if unowned_source_pages.is_empty() {
        // Every source page of this split work currently belongs to a stored work. Create it
        // inside the same RelinkPages transaction that moves its source pages so an
        // interrupted load never leaves a 0-page work behind.
        planned_changes.relink_created_works.insert(new_anime_id);
        for partial_page in &seed_line.partial_source_pages {
            push_move(planned_changes, partial_page, None, new_anime_id, true);
        }
    } else {
        planned_changes
            .creates
            .push(SeedLoadPlanItem::Create(NewAnime {
                anime_id: new_anime_id,
                source_pages: unowned_source_pages,
                partial_source_pages: seed_line.partial_source_pages.clone(),
            }));
    }
}

/// Plans one line's create, links, moves, demotions and renames.
fn plan_line(
    seed_line: &SeedLine,
    line_work: LineWork,
    stored_links: &StoredLinks<'_>,
    listed_pages: &ListedPages<'_>,
    planned_changes: &mut PlannedChanges,
) {
    let anime_id = line_work.get_anime_id();
    if let LineWork::New(new_anime_id) = line_work {
        plan_new_line_creation(seed_line, new_anime_id, stored_links, planned_changes);
    }

    for page_key in &seed_line.source_pages {
        match stored_links.source_owner_by_page.get(page_key) {
            Some(&owner_id) if owner_id == anime_id => {}
            Some(&owner_id) => {
                *planned_changes
                    .source_pages_lost
                    .entry(owner_id)
                    .or_default()
                    .entry(anime_id)
                    .or_default() += 1;
                push_move(planned_changes, page_key, Some(owner_id), anime_id, false);
            }
            None if matches!(line_work, LineWork::New(_)) => {}
            None => plan_new_source_page(
                page_key,
                anime_id,
                stored_links,
                listed_pages,
                planned_changes,
            ),
        }
        if let LineWork::Stored(_) = line_work {
            plan_held_page_of_provider(
                seed_line,
                page_key,
                anime_id,
                stored_links,
                listed_pages,
                planned_changes,
            );
        }
    }

    if let LineWork::Stored(_) = line_work {
        for page_key in &seed_line.partial_source_pages {
            plan_partial_page(
                page_key,
                anime_id,
                stored_links,
                &listed_pages.source_pages,
                planned_changes,
            );
        }
    }
}

/// Plans a source page no work holds as a source: a rename of a missing/dead held page, or a link.
fn plan_new_source_page(
    page_key: &PageKey,
    anime_id: Uuid,
    stored_links: &StoredLinks<'_>,
    listed_pages: &ListedPages<'_>,
    planned_changes: &mut PlannedChanges,
) {
    let renamed_page =
        find_held_page_of_provider(stored_links, anime_id, page_key).filter(|held_page| {
            !listed_pages.all_pages.contains(held_page)
                && stored_links.missing_or_dead_pages.contains(held_page)
        });
    if let Some(old_page_key) = renamed_page {
        let mut renamed_works = vec![anime_id];
        renamed_works.extend(
            stored_links
                .partial_holders_by_page
                .get(old_page_key)
                .into_iter()
                .flatten(),
        );
        planned_changes.changed_works.extend(&renamed_works);
        // A rename keeps the work's page count per provider, so it never has to share a
        // request with a move, and RelinkPages refuses a page named by both.
        planned_changes.relinks.push((
            RelinkOperation::Rename(PageRename {
                old_page_key: old_page_key.clone(),
                new_page_key: page_key.clone(),
            }),
            Vec::new(),
        ));
    } else {
        push_move(planned_changes, page_key, None, anime_id, false);
    }
}

/// Demotes the work's other source page of `page_key`'s provider when nothing else frees it.
///
/// A work holds one source page per provider, so the held page must go before `page_key`
/// arrives. Another line listing it as a source moves it away, this line listing it as a
/// partial source demotes it in [`plan_partial_page`], and a rename replaces an unlisted page
/// when `page_key` is no work's source. Otherwise it stays with the work as a partial source.
fn plan_held_page_of_provider(
    seed_line: &SeedLine,
    page_key: &PageKey,
    anime_id: Uuid,
    stored_links: &StoredLinks<'_>,
    listed_pages: &ListedPages<'_>,
    planned_changes: &mut PlannedChanges,
) {
    let Some(held_page) = find_held_page_of_provider(stored_links, anime_id, page_key) else {
        return;
    };
    let is_moved_away = listed_pages.source_pages.contains(held_page);
    let is_demoted_by_line = seed_line.partial_source_pages.contains(held_page);
    let is_renamed = !listed_pages.all_pages.contains(held_page)
        && stored_links.missing_or_dead_pages.contains(held_page)
        && !stored_links.source_owner_by_page.contains_key(page_key);
    if is_moved_away || is_demoted_by_line || is_renamed {
        return;
    }
    push_move(planned_changes, held_page, Some(anime_id), anime_id, true);
}

/// Finds the other source page `anime_id` holds of `page_key`'s provider, if any.
fn find_held_page_of_provider<'a>(
    stored_links: &StoredLinks<'a>,
    anime_id: Uuid,
    page_key: &PageKey,
) -> Option<&'a PageKey> {
    stored_links
        .source_pages_by_work
        .get(&anime_id)?
        .iter()
        .copied()
        .find(|held_page| held_page.provider() == page_key.provider() && *held_page != page_key)
}

/// Plans a partial-source page of a stored work's line.
fn plan_partial_page(
    page_key: &PageKey,
    anime_id: Uuid,
    stored_links: &StoredLinks<'_>,
    listed_source_pages: &HashSet<&PageKey>,
    planned_changes: &mut PlannedChanges,
) {
    if stored_links.has_partial_link(anime_id, page_key) {
        return;
    }
    let is_own_source = stored_links.source_owner_by_page.get(page_key) == Some(&anime_id);
    if is_own_source && listed_source_pages.contains(page_key) {
        // Another line takes it as a source; that move frees it, and the link follows.
        push_move(planned_changes, page_key, None, anime_id, true);
    } else if is_own_source {
        push_move(planned_changes, page_key, Some(anime_id), anime_id, true);
    } else {
        push_move(planned_changes, page_key, None, anime_id, true);
    }
}

/// Adds a link or move, and marks the works it changes.
fn push_move(
    planned_changes: &mut PlannedChanges,
    page_key: &PageKey,
    from_anime_id: Option<Uuid>,
    to_anime_id: Uuid,
    is_partial_source: bool,
) {
    let mut touched_works = vec![to_anime_id];
    touched_works.extend(from_anime_id);
    planned_changes.changed_works.extend(&touched_works);
    planned_changes.relinks.push((
        RelinkOperation::Move(PageMove {
            page_key: page_key.clone(),
            from_anime_id,
            to_anime_id,
            is_partial_source,
        }),
        touched_works,
    ));
}

/// Writes the planned changes out as plan items in apply order.
fn write_plan_items(
    planned_changes: PlannedChanges,
    stored_links: &StoredLinks<'_>,
) -> Vec<SeedLoadPlanItem> {
    let PlannedChanges {
        creates,
        relinks,
        relink_created_works,
        changed_works,
        new_works,
        source_pages_lost,
    } = planned_changes;
    let deletes = plan_deletes(&source_pages_lost, &relinks, stored_links);
    let deleted_works: HashSet<Uuid> = deletes.iter().map(|&(anime_id, _)| anime_id).collect();

    let mut plan_items = creates;
    plan_items.extend(group_relinks(relinks, &relink_created_works));
    plan_items.extend(deletes.into_iter().map(|(anime_id, merged_into_anime_id)| {
        SeedLoadPlanItem::Delete {
            anime_id,
            merged_into_anime_id,
        }
    }));
    plan_items.extend(
        changed_works
            .union(&new_works)
            .filter(|anime_id| !deleted_works.contains(anime_id))
            .map(|&anime_id| SeedLoadPlanItem::Refresh {
                anime_id,
                is_new_work: new_works.contains(&anime_id),
            }),
    );
    plan_items
}

/// Plans a delete for each stored work the moves leave without source pages.
///
/// Returns each emptied work with the work it was merged into.
fn plan_deletes(
    source_pages_lost: &BTreeMap<Uuid, BTreeMap<Uuid, usize>>,
    relinks: &[(RelinkOperation, Vec<Uuid>)],
    stored_links: &StoredLinks<'_>,
) -> Vec<(Uuid, Uuid)> {
    let demoted_pages: HashSet<&PageKey> = relinks
        .iter()
        .filter_map(|(relink_operation, _)| match relink_operation {
            RelinkOperation::Move(page_move)
                if page_move.is_partial_source && page_move.from_anime_id.is_some() =>
            {
                Some(&page_move.page_key)
            }
            RelinkOperation::Move(_) | RelinkOperation::Rename(_) => None,
        })
        .collect();
    source_pages_lost
        .iter()
        .filter_map(|(&anime_id, lost_by_receiver)| {
            let held_count =
                stored_links
                    .source_pages_by_work
                    .get(&anime_id)
                    .map_or(0, |source_pages| {
                        source_pages
                            .iter()
                            .filter(|page_key| !demoted_pages.contains(*page_key))
                            .count()
                    });
            let lost_count: usize = lost_by_receiver.values().sum();
            if lost_count < held_count {
                return None;
            }
            // Most pages first, then the smaller work ID, so the choice never depends on order.
            let merged_into_anime_id = lost_by_receiver
                .iter()
                .max_by(|left, right| left.1.cmp(right.1).then(right.0.cmp(left.0)))
                .map(|(&receiver_id, _)| receiver_id)?;
            Some((anime_id, merged_into_anime_id))
        })
        .collect()
}

/// Groups relink operations that share a work into one item each, ordered by smallest page key.
fn group_relinks(
    relinks: Vec<(RelinkOperation, Vec<Uuid>)>,
    relink_created_works: &HashSet<Uuid>,
) -> Vec<SeedLoadPlanItem> {
    let mut group_by_work: HashMap<Uuid, usize> = HashMap::new();
    let mut group_parents: Vec<usize> = Vec::with_capacity(relinks.len());
    for (operation_index, (_, touched_works)) in relinks.iter().enumerate() {
        group_parents.push(operation_index);
        for anime_id in touched_works {
            match group_by_work.get(anime_id) {
                Some(&other_index) => join_groups(&mut group_parents, operation_index, other_index),
                None => {
                    group_by_work.insert(*anime_id, operation_index);
                }
            }
        }
    }

    let mut groups: BTreeMap<usize, Vec<RelinkOperation>> = BTreeMap::new();
    for (operation_index, (relink_operation, _)) in relinks.into_iter().enumerate() {
        let root = find_group_root(&mut group_parents, operation_index);
        groups.entry(root).or_default().push(relink_operation);
    }
    let mut ordered_groups: Vec<Vec<RelinkOperation>> = groups.into_values().collect();
    for group in &mut ordered_groups {
        group.sort_by(|left, right| {
            left.find_smallest_page_key()
                .cmp(right.find_smallest_page_key())
        });
    }
    ordered_groups.sort_by(|left, right| {
        left.first()
            .map(RelinkOperation::find_smallest_page_key)
            .cmp(&right.first().map(RelinkOperation::find_smallest_page_key))
    });
    ordered_groups
        .into_iter()
        .map(|group| build_relink_plan_item(group, relink_created_works))
        .collect()
}

/// Assembles one `Relink` plan item from a sorted connected group of relink operations.
fn build_relink_plan_item(
    group: Vec<RelinkOperation>,
    relink_created_works: &HashSet<Uuid>,
) -> SeedLoadPlanItem {
    let mut page_moves = Vec::new();
    let mut page_renames = Vec::new();
    let mut create_anime_ids = BTreeSet::new();
    for relink_operation in group {
        match relink_operation {
            RelinkOperation::Move(page_move) => {
                if !page_move.is_partial_source
                    && relink_created_works.contains(&page_move.to_anime_id)
                {
                    create_anime_ids.insert(page_move.to_anime_id);
                }
                page_moves.push(page_move);
            }
            RelinkOperation::Rename(page_rename) => page_renames.push(page_rename),
        }
    }
    SeedLoadPlanItem::Relink {
        page_moves,
        page_renames,
        create_anime_ids: create_anime_ids.into_iter().collect(),
    }
}

/// Finds the root of `operation_index`'s group, shortening the path on the way.
fn find_group_root(group_parents: &mut [usize], operation_index: usize) -> usize {
    let mut root = operation_index;
    while group_parents[root] != root {
        root = group_parents[root];
    }
    let mut current = operation_index;
    while group_parents[current] != root {
        let next = group_parents[current];
        group_parents[current] = root;
        current = next;
    }
    root
}

/// Joins the groups of two operations, keeping the smaller index as the root.
fn join_groups(group_parents: &mut [usize], first_index: usize, second_index: usize) {
    let first_root = find_group_root(group_parents, first_index);
    let second_root = find_group_root(group_parents, second_index);
    let (kept_root, joined_root) = if first_root <= second_root {
        (first_root, second_root)
    } else {
        (second_root, first_root)
    };
    group_parents[joined_root] = kept_root;
}

/// Writes plan items as JSON Lines, one item per line.
///
/// # Errors
///
/// Returns a [`SeedLoadError`] if an item cannot be serialized, which no plan item can fail.
pub fn write_plan_lines(plan_items: &[SeedLoadPlanItem]) -> Result<Vec<u8>, SeedLoadError> {
    let mut plan_bytes = Vec::new();
    for plan_item in plan_items {
        serde_json::to_writer(&mut plan_bytes, plan_item).map_err(|err| {
            SeedLoadError::new(
                SeedLoadErrorKind::PlanSerialization,
                format!("plan item cannot be written: {err}"),
            )
        })?;
        plan_bytes.push(b'\n');
    }
    Ok(plan_bytes)
}

/// Reads `item_count` plan items from index `first_item` of a plan file.
///
/// # Errors
///
/// Returns a [`SeedLoadError`] naming `plan_key` and the line when a line is not a plan item,
/// or when the file ends before the last requested item.
pub fn read_plan_items(
    plan_key: &str,
    plan_text: &str,
    first_item: u64,
    item_count: u32,
) -> Result<Vec<SeedLoadPlanItem>, SeedLoadError> {
    // An index past usize skips every line, so the short-file check below reports it.
    let first_index = usize::try_from(first_item).unwrap_or(usize::MAX);
    let wanted_count = usize::try_from(item_count).unwrap_or(usize::MAX);
    let plan_items = plan_text
        .lines()
        .enumerate()
        .skip(first_index)
        .take(wanted_count)
        .map(|(line_index, line_text)| {
            serde_json::from_str(line_text).map_err(|err| {
                SeedLoadError::new(
                    SeedLoadErrorKind::MalformedPlan,
                    format!(
                        "{plan_key} line {} is not a plan item: {err}",
                        line_index.saturating_add(1)
                    ),
                )
            })
        })
        .collect::<Result<Vec<SeedLoadPlanItem>, SeedLoadError>>()?;
    if plan_items.len() < wanted_count {
        return Err(build_truncated_plan_error(
            plan_key,
            first_item,
            item_count,
            plan_items.len(),
        ));
    }
    Ok(plan_items)
}

/// Parses `item_count` plan items from the start of `plan_slice` and returns the bytes consumed.
///
/// Used with byte-range reads starting at the workflow's `byte_offset`, so each batch parses only
/// its own slice and advances `next_byte_offset` by the returned byte count.
///
/// # Errors
///
/// Returns [`SeedLoadError::is_malformed_plan`] when a line is invalid JSON, or
/// [`SeedLoadError::is_truncated_plan`] when `plan_slice` holds fewer than `item_count` items.
pub fn parse_plan_lines_prefix(
    plan_key: &str,
    plan_slice: &str,
    first_item: u64,
    item_count: u32,
) -> Result<(Vec<SeedLoadPlanItem>, u64), SeedLoadError> {
    let wanted_count = usize::try_from(item_count).unwrap_or(usize::MAX);
    let mut plan_items = Vec::with_capacity(wanted_count);
    let mut bytes_consumed: usize = 0;

    for raw_line in plan_slice.split_inclusive('\n') {
        if plan_items.len() == wanted_count {
            break;
        }
        let line_text = raw_line.trim_end_matches(['\r', '\n']);
        let line_number = first_item
            .saturating_add(u64::try_from(plan_items.len()).unwrap_or(u64::MAX))
            .saturating_add(1);
        let plan_item = serde_json::from_str(line_text).map_err(|err| {
            SeedLoadError::new(
                SeedLoadErrorKind::MalformedPlan,
                format!("{plan_key} line {line_number} is not a plan item: {err}"),
            )
        })?;
        plan_items.push(plan_item);
        bytes_consumed = bytes_consumed.saturating_add(raw_line.len());
    }

    if plan_items.len() < wanted_count {
        return Err(build_truncated_plan_error(
            plan_key,
            first_item,
            item_count,
            plan_items.len(),
        ));
    }
    Ok((
        plan_items,
        u64::try_from(bytes_consumed).unwrap_or(u64::MAX),
    ))
}

/// Builds a truncated-plan error naming the missing item index and requested range.
fn build_truncated_plan_error(
    plan_key: &str,
    first_item: u64,
    item_count: u32,
    read_count: usize,
) -> SeedLoadError {
    SeedLoadError::new(
        SeedLoadErrorKind::TruncatedPlan,
        format!(
            "{plan_key} ends before item {}; the load asked for items {first_item} to {}",
            first_item.saturating_add(u64::try_from(read_count).unwrap_or(u64::MAX)),
            first_item
                .saturating_add(u64::from(item_count))
                .saturating_sub(1),
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_page_key(text: &str) -> PageKey {
        text.parse().expect("valid test page key")
    }

    fn build_seed_line(source_pages: &[&str], partial_source_pages: &[&str]) -> SeedLine {
        SeedLine {
            source_pages: source_pages
                .iter()
                .map(|text| parse_page_key(text))
                .collect(),
            partial_source_pages: partial_source_pages
                .iter()
                .map(|text| parse_page_key(text))
                .collect(),
        }
    }

    fn build_page_owner(
        page_text: &str,
        anime_id: Uuid,
        is_partial_source: bool,
    ) -> AnimePageOwner {
        AnimePageOwner {
            page_key: parse_page_key(page_text),
            anime_id,
            is_partial_source,
            is_missing_or_dead: false,
        }
    }

    fn build_missing_page_owner(page_text: &str, anime_id: Uuid) -> AnimePageOwner {
        AnimePageOwner {
            page_key: parse_page_key(page_text),
            anime_id,
            is_partial_source: false,
            is_missing_or_dead: true,
        }
    }

    fn build_work_id(number: u128) -> Uuid {
        Uuid::from_u128(number)
    }

    fn build_numbered_ids() -> impl FnMut() -> Uuid {
        let mut next_number = 1_000;
        move || {
            next_number += 1;
            build_work_id(next_number)
        }
    }

    fn build_page_move(
        page_text: &str,
        from: Option<Uuid>,
        to: Uuid,
        is_partial: bool,
    ) -> PageMove {
        PageMove {
            page_key: parse_page_key(page_text),
            from_anime_id: from,
            to_anime_id: to,
            is_partial_source: is_partial,
        }
    }

    fn build_refresh_item(anime_id: Uuid, is_new_work: bool) -> SeedLoadPlanItem {
        SeedLoadPlanItem::Refresh {
            anime_id,
            is_new_work,
        }
    }

    #[test]
    fn build_seed_load_plan_stored_seed_returns_empty_plan() {
        let stored_work = build_work_id(1);
        let plan = build_seed_load_plan(
            &[build_seed_line(
                &["mal:anime:1", "kitsu:anime:1"],
                &["mal:anime:9"],
            )],
            &[
                build_page_owner("mal:anime:1", stored_work, false),
                build_page_owner("kitsu:anime:1", stored_work, false),
                build_page_owner("mal:anime:9", stored_work, true),
            ],
            build_numbered_ids(),
        );
        assert_eq!(plan, Vec::new());
    }

    #[test]
    fn build_seed_load_plan_new_pages_link_to_stored_work_and_new_line_creates_work() {
        let stored_work = build_work_id(1);
        let plan = build_seed_load_plan(
            &[
                build_seed_line(&["mal:anime:1", "kitsu:anime:1"], &["mal:anime:9"]),
                build_seed_line(&["mal:anime:999"], &["mal:anime:1"]),
            ],
            &[build_page_owner("mal:anime:1", stored_work, false)],
            build_numbered_ids(),
        );
        assert_eq!(
            plan,
            vec![
                SeedLoadPlanItem::Create(NewAnime {
                    anime_id: build_work_id(1_001),
                    source_pages: vec![parse_page_key("mal:anime:999")],
                    partial_source_pages: vec![parse_page_key("mal:anime:1")],
                }),
                SeedLoadPlanItem::Relink {
                    page_moves: vec![
                        build_page_move("mal:anime:9", None, stored_work, true),
                        build_page_move("kitsu:anime:1", None, stored_work, false),
                    ],
                    page_renames: Vec::new(),
                    create_anime_ids: Vec::new(),
                },
                build_refresh_item(stored_work, false),
                build_refresh_item(build_work_id(1_001), true),
            ]
        );
    }

    #[test]
    fn build_seed_load_plan_joined_works_move_pages_and_delete_emptied_work() {
        let larger_work = build_work_id(2);
        let smaller_work = build_work_id(1);
        let plan = build_seed_load_plan(
            &[build_seed_line(
                &["mal:anime:5", "anilist:anime:5", "kitsu:anime:5"],
                &[],
            )],
            &[
                build_page_owner("mal:anime:5", larger_work, false),
                build_page_owner("anilist:anime:5", larger_work, false),
                build_page_owner("kitsu:anime:5", smaller_work, false),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan,
            vec![
                SeedLoadPlanItem::Relink {
                    page_moves: vec![build_page_move(
                        "kitsu:anime:5",
                        Some(smaller_work),
                        larger_work,
                        false,
                    )],
                    page_renames: Vec::new(),
                    create_anime_ids: Vec::new(),
                },
                SeedLoadPlanItem::Delete {
                    anime_id: smaller_work,
                    merged_into_anime_id: larger_work,
                },
                build_refresh_item(larger_work, false),
            ]
        );
    }

    #[test]
    fn build_seed_load_plan_split_work_keeps_larger_part_and_creates_other() {
        let split_work = build_work_id(1);
        let plan = build_seed_load_plan(
            &[
                build_seed_line(&["anidb:anime:3", "kitsu:anime:3"], &[]),
                build_seed_line(&["mal:anime:3", "anilist:anime:3"], &[]),
            ],
            &[
                build_page_owner("mal:anime:3", split_work, false),
                build_page_owner("anilist:anime:3", split_work, false),
                build_page_owner("kitsu:anime:3", split_work, false),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan,
            vec![
                SeedLoadPlanItem::Create(NewAnime {
                    anime_id: build_work_id(1_001),
                    source_pages: vec![parse_page_key("anidb:anime:3")],
                    partial_source_pages: Vec::new(),
                }),
                SeedLoadPlanItem::Relink {
                    page_moves: vec![build_page_move(
                        "kitsu:anime:3",
                        Some(split_work),
                        build_work_id(1_001),
                        false,
                    )],
                    page_renames: Vec::new(),
                    create_anime_ids: Vec::new(),
                },
                build_refresh_item(split_work, false),
                build_refresh_item(build_work_id(1_001), true),
            ]
        );
    }

    #[test]
    fn build_seed_load_plan_split_without_unowned_pages_creates_work_inside_relink() {
        let split_work = build_work_id(1);
        let plan = build_seed_load_plan(
            &[
                build_seed_line(&["mal:anime:3", "anilist:anime:3"], &[]),
                build_seed_line(&["kitsu:anime:3"], &["mal:anime:3"]),
            ],
            &[
                build_page_owner("mal:anime:3", split_work, false),
                build_page_owner("anilist:anime:3", split_work, false),
                build_page_owner("kitsu:anime:3", split_work, false),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan,
            vec![
                SeedLoadPlanItem::Relink {
                    page_moves: vec![
                        build_page_move("mal:anime:3", None, build_work_id(1_001), true),
                        build_page_move(
                            "kitsu:anime:3",
                            Some(split_work),
                            build_work_id(1_001),
                            false,
                        ),
                    ],
                    page_renames: Vec::new(),
                    create_anime_ids: vec![build_work_id(1_001)],
                },
                build_refresh_item(split_work, false),
                build_refresh_item(build_work_id(1_001), true),
            ]
        );
    }

    #[test]
    fn build_seed_load_plan_unlisted_held_page_renamed_with_partial_holders_refreshed() {
        let renamed_work = build_work_id(1);
        let partial_holder = build_work_id(2);
        let plan = build_seed_load_plan(
            &[build_seed_line(
                &["mal:anime:1", "anime_planet:anime:new-slug"],
                &[],
            )],
            &[
                build_page_owner("mal:anime:1", renamed_work, false),
                build_missing_page_owner("anime_planet:anime:old-slug", renamed_work),
                build_page_owner("anime_planet:anime:old-slug", partial_holder, true),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan,
            vec![
                SeedLoadPlanItem::Relink {
                    page_moves: Vec::new(),
                    page_renames: vec![PageRename {
                        old_page_key: parse_page_key("anime_planet:anime:old-slug"),
                        new_page_key: parse_page_key("anime_planet:anime:new-slug"),
                    }],
                    create_anime_ids: Vec::new(),
                },
                build_refresh_item(renamed_work, false),
                build_refresh_item(partial_holder, false),
            ]
        );
    }

    #[test]
    fn build_seed_load_plan_unlisted_live_held_page_demoted_instead_of_renamed() {
        let stored_work = build_work_id(1);
        let partial_holder = build_work_id(2);
        let plan = build_seed_load_plan(
            &[build_seed_line(
                &["mal:anime:1", "anime_planet:anime:new-slug"],
                &[],
            )],
            &[
                build_page_owner("mal:anime:1", stored_work, false),
                build_page_owner("anime_planet:anime:old-slug", stored_work, false),
                build_page_owner("anime_planet:anime:old-slug", partial_holder, true),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan,
            vec![
                SeedLoadPlanItem::Relink {
                    page_moves: vec![
                        build_page_move("anime_planet:anime:new-slug", None, stored_work, false),
                        build_page_move(
                            "anime_planet:anime:old-slug",
                            Some(stored_work),
                            stored_work,
                            true,
                        ),
                    ],
                    page_renames: Vec::new(),
                    create_anime_ids: Vec::new(),
                },
                build_refresh_item(stored_work, false),
            ]
        );
    }

    #[test]
    fn build_seed_load_plan_held_page_listed_elsewhere_demoted_instead_of_renamed() {
        let stored_work = build_work_id(1);
        let plan = build_seed_load_plan(
            &[
                build_seed_line(&["mal:anime:1", "anime_planet:anime:new-slug"], &[]),
                build_seed_line(&["mal:anime:2"], &["anime_planet:anime:old-slug"]),
            ],
            &[
                build_page_owner("mal:anime:1", stored_work, false),
                build_page_owner("anime_planet:anime:old-slug", stored_work, false),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan[1],
            SeedLoadPlanItem::Relink {
                page_moves: vec![
                    build_page_move("anime_planet:anime:new-slug", None, stored_work, false),
                    build_page_move(
                        "anime_planet:anime:old-slug",
                        Some(stored_work),
                        stored_work,
                        true,
                    ),
                ],
                page_renames: Vec::new(),
                create_anime_ids: Vec::new(),
            }
        );
    }

    #[test]
    fn build_seed_load_plan_unlisted_page_of_moved_in_provider_demoted_in_same_request() {
        let receiving_work = build_work_id(1);
        let emptied_work = build_work_id(2);
        let plan = build_seed_load_plan(
            &[build_seed_line(&["mal:anime:5", "kitsu:anime:77"], &[])],
            &[
                build_page_owner("mal:anime:5", receiving_work, false),
                build_page_owner("kitsu:anime:5", receiving_work, false),
                build_page_owner("kitsu:anime:77", emptied_work, false),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan,
            vec![
                SeedLoadPlanItem::Relink {
                    page_moves: vec![
                        build_page_move(
                            "kitsu:anime:5",
                            Some(receiving_work),
                            receiving_work,
                            true,
                        ),
                        build_page_move(
                            "kitsu:anime:77",
                            Some(emptied_work),
                            receiving_work,
                            false,
                        ),
                    ],
                    page_renames: Vec::new(),
                    create_anime_ids: Vec::new(),
                },
                SeedLoadPlanItem::Delete {
                    anime_id: emptied_work,
                    merged_into_anime_id: receiving_work,
                },
                build_refresh_item(receiving_work, false),
            ]
        );
    }

    #[test]
    fn build_seed_load_plan_work_keeping_unlisted_page_not_deleted() {
        let losing_work = build_work_id(1);
        let taking_work = build_work_id(2);
        let plan = build_seed_load_plan(
            &[build_seed_line(
                &[
                    "mal:anime:9",
                    "anilist:anime:9",
                    "kitsu:anime:9",
                    "anime_planet:anime:nine",
                    "animeschedule:anime:nine",
                ],
                &[],
            )],
            &[
                build_page_owner("mal:anime:9", losing_work, false),
                build_page_owner("anilist:anime:9", losing_work, false),
                build_page_owner("anidb:anime:9", losing_work, false),
                build_page_owner("kitsu:anime:9", taking_work, false),
                build_page_owner("anime_planet:anime:nine", taking_work, false),
                build_page_owner("animeschedule:anime:nine", taking_work, false),
            ],
            build_numbered_ids(),
        );
        assert!(
            plan.iter()
                .all(|plan_item| !matches!(plan_item, SeedLoadPlanItem::Delete { .. })),
            "a work still holding anidb:anime:9 must not be deleted: {plan:?}"
        );
        assert_eq!(plan.last(), Some(&build_refresh_item(taking_work, false)));
    }

    #[test]
    fn build_seed_load_plan_work_emptied_into_two_works_merged_into_one_taking_most() {
        let first_taker = build_work_id(1);
        let second_taker = build_work_id(2);
        let emptied_work = build_work_id(3);
        let plan = build_seed_load_plan(
            &[
                build_seed_line(
                    &[
                        "mal:anime:1",
                        "anime_planet:anime:p",
                        "animeschedule:anime:p",
                        "livechart:anime:1",
                    ],
                    &[],
                ),
                build_seed_line(
                    &[
                        "anilist:anime:1",
                        "kitsu:anime:1",
                        "ann:anime:1",
                        "anisearch:anime:1",
                        "simkl:anime:1",
                    ],
                    &[],
                ),
            ],
            &[
                build_page_owner("anime_planet:anime:p", first_taker, false),
                build_page_owner("animeschedule:anime:p", first_taker, false),
                build_page_owner("livechart:anime:1", first_taker, false),
                build_page_owner("ann:anime:1", second_taker, false),
                build_page_owner("anisearch:anime:1", second_taker, false),
                build_page_owner("simkl:anime:1", second_taker, false),
                build_page_owner("mal:anime:1", emptied_work, false),
                build_page_owner("anilist:anime:1", emptied_work, false),
                build_page_owner("kitsu:anime:1", emptied_work, false),
            ],
            build_numbered_ids(),
        );
        assert!(plan.contains(&SeedLoadPlanItem::Delete {
            anime_id: emptied_work,
            merged_into_anime_id: second_taker,
        }));
        assert!(
            !plan
                .iter()
                .any(|plan_item| matches!(plan_item, SeedLoadPlanItem::Create(_)))
        );
    }

    #[test]
    fn build_seed_load_plan_three_way_swap_shares_one_relink_request() {
        let first_work = build_work_id(1);
        let second_work = build_work_id(2);
        let third_work = build_work_id(3);
        let plan = build_seed_load_plan(
            &[
                build_seed_line(&["mal:anime:1", "kitsu:anime:2"], &[]),
                build_seed_line(&["mal:anime:2", "kitsu:anime:3"], &[]),
                build_seed_line(&["mal:anime:3", "kitsu:anime:1"], &[]),
            ],
            &[
                build_page_owner("mal:anime:1", first_work, false),
                build_page_owner("kitsu:anime:1", first_work, false),
                build_page_owner("mal:anime:2", second_work, false),
                build_page_owner("kitsu:anime:2", second_work, false),
                build_page_owner("mal:anime:3", third_work, false),
                build_page_owner("kitsu:anime:3", third_work, false),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan[0],
            SeedLoadPlanItem::Relink {
                page_moves: vec![
                    build_page_move("kitsu:anime:1", Some(first_work), third_work, false),
                    build_page_move("kitsu:anime:2", Some(second_work), first_work, false),
                    build_page_move("kitsu:anime:3", Some(third_work), second_work, false),
                ],
                page_renames: Vec::new(),
                create_anime_ids: Vec::new(),
            }
        );
        assert_eq!(plan.len(), 4);
    }

    #[test]
    fn build_seed_load_plan_own_source_taken_elsewhere_linked_back_as_partial() {
        let stored_work = build_work_id(1);
        let plan = build_seed_load_plan(
            &[
                build_seed_line(&["mal:anime:1"], &["kitsu:anime:1"]),
                build_seed_line(&["kitsu:anime:1", "anilist:anime:7"], &[]),
            ],
            &[
                build_page_owner("mal:anime:1", stored_work, false),
                build_page_owner("kitsu:anime:1", stored_work, false),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan[1],
            SeedLoadPlanItem::Relink {
                page_moves: vec![
                    build_page_move("kitsu:anime:1", None, stored_work, true),
                    build_page_move(
                        "kitsu:anime:1",
                        Some(stored_work),
                        build_work_id(1_001),
                        false
                    ),
                ],
                page_renames: Vec::new(),
                create_anime_ids: Vec::new(),
            }
        );
    }

    #[test]
    fn build_seed_load_plan_ties_go_to_smallest_line_key_then_smaller_work_id() {
        let tied_work = build_work_id(5);
        let line_tie_plan = build_seed_load_plan(
            &[
                build_seed_line(&["kitsu:anime:8", "anilist:anime:20"], &[]),
                build_seed_line(&["mal:anime:9", "anidb:anime:20"], &[]),
            ],
            &[
                build_page_owner("kitsu:anime:8", tied_work, false),
                build_page_owner("mal:anime:9", tied_work, false),
            ],
            build_numbered_ids(),
        );
        assert!(line_tie_plan.contains(&SeedLoadPlanItem::Create(NewAnime {
            anime_id: build_work_id(1_001),
            source_pages: vec![parse_page_key("anilist:anime:20")],
            partial_source_pages: Vec::new(),
        })));

        let smaller_work = build_work_id(1);
        let larger_work = build_work_id(2);
        let work_tie_plan = build_seed_load_plan(
            &[build_seed_line(&["mal:anime:30", "kitsu:anime:30"], &[])],
            &[
                build_page_owner("mal:anime:30", larger_work, false),
                build_page_owner("kitsu:anime:30", smaller_work, false),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            work_tie_plan[0],
            SeedLoadPlanItem::Relink {
                page_moves: vec![build_page_move(
                    "mal:anime:30",
                    Some(larger_work),
                    smaller_work,
                    false
                )],
                page_renames: Vec::new(),
                create_anime_ids: Vec::new(),
            }
        );
    }

    #[test]
    fn build_seed_load_plan_swapped_pages_share_one_relink_request() {
        let first_work = build_work_id(1);
        let second_work = build_work_id(2);
        let plan = build_seed_load_plan(
            &[
                build_seed_line(&["mal:anime:1", "anilist:anime:1", "kitsu:anime:2"], &[]),
                build_seed_line(&["mal:anime:2", "anilist:anime:2", "kitsu:anime:1"], &[]),
            ],
            &[
                build_page_owner("mal:anime:1", first_work, false),
                build_page_owner("anilist:anime:1", first_work, false),
                build_page_owner("kitsu:anime:1", first_work, false),
                build_page_owner("mal:anime:2", second_work, false),
                build_page_owner("anilist:anime:2", second_work, false),
                build_page_owner("kitsu:anime:2", second_work, false),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan,
            vec![
                SeedLoadPlanItem::Relink {
                    page_moves: vec![
                        build_page_move("kitsu:anime:1", Some(first_work), second_work, false),
                        build_page_move("kitsu:anime:2", Some(second_work), first_work, false),
                    ],
                    page_renames: Vec::new(),
                    create_anime_ids: Vec::new(),
                },
                build_refresh_item(first_work, false),
                build_refresh_item(second_work, false),
            ]
        );
    }

    #[test]
    fn build_seed_load_plan_own_source_listed_as_partial_demoted() {
        let stored_work = build_work_id(1);
        let plan = build_seed_load_plan(
            &[build_seed_line(&["mal:anime:1"], &["kitsu:anime:1"])],
            &[
                build_page_owner("mal:anime:1", stored_work, false),
                build_page_owner("kitsu:anime:1", stored_work, false),
            ],
            build_numbered_ids(),
        );
        assert_eq!(
            plan,
            vec![
                SeedLoadPlanItem::Relink {
                    page_moves: vec![build_page_move(
                        "kitsu:anime:1",
                        Some(stored_work),
                        stored_work,
                        true,
                    )],
                    page_renames: Vec::new(),
                    create_anime_ids: Vec::new(),
                },
                build_refresh_item(stored_work, false),
            ]
        );
    }

    #[test]
    fn build_seed_load_plan_reordered_lines_give_same_plan() {
        let stored_work = build_work_id(1);
        let seed_lines = vec![
            build_seed_line(&["mal:anime:3", "anilist:anime:3"], &[]),
            build_seed_line(&["anidb:anime:3", "kitsu:anime:3"], &["mal:anime:3"]),
            build_seed_line(&["mal:anime:8"], &[]),
        ];
        let page_owners = [
            build_page_owner("mal:anime:3", stored_work, false),
            build_page_owner("kitsu:anime:3", stored_work, false),
        ];
        let mut reversed_lines = seed_lines.clone();
        reversed_lines.reverse();
        assert_eq!(
            build_seed_load_plan(&seed_lines, &page_owners, build_numbered_ids()),
            build_seed_load_plan(&reversed_lines, &page_owners, build_numbered_ids())
        );
    }

    #[test]
    fn read_seed_lines_valid_file_reads_lines_and_skips_blank_lines() {
        let seed_lines = read_seed_lines(
            "cleaned_seed.jsonl",
            "{\"source_pages\":[\"mal:anime:1\"],\"partial_source_pages\":[\"kitsu:anime:2\"]}\n\n\
             {\"source_pages\":[\"anime_planet:anime:cowboy-bebop\"]}\n",
        )
        .expect("valid seed");
        assert_eq!(
            seed_lines,
            vec![
                build_seed_line(&["mal:anime:1"], &["kitsu:anime:2"]),
                build_seed_line(&["anime_planet:anime:cowboy-bebop"], &[]),
            ]
        );
    }

    #[test]
    fn read_seed_lines_refused_lines_name_file_line_and_reason() {
        let refused_cases = [
            (
                "[\"mal:anime:1\"]",
                "cleaned_seed.jsonl line 1: not a JSON object with source_pages and \
                 partial_source_pages",
            ),
            (
                "{\"source_pages\":[]}",
                "cleaned_seed.jsonl line 1: lists no source page; every work needs at least one",
            ),
            (
                "{\"source_pages\":[\"mal:anime:1\",\"mal:anime:2\"]}",
                "cleaned_seed.jsonl line 1: lists two mal source pages, mal:anime:1 and \
                 mal:anime:2; a work has one source page per provider",
            ),
            (
                "{\"source_pages\":[\"mal:anime:1\"],\"partial_source_pages\":[\"mal:anime:1\"]}",
                "cleaned_seed.jsonl line 1: lists page mal:anime:1 twice",
            ),
            (
                "{\"source_pages\":[\"mal:21\"]}",
                "cleaned_seed.jsonl line 1: page key \"mal:21\" refused: page key \"mal:21\" \
                 does not read provider:entity_type:address",
            ),
            (
                "{\"source_pages\":[\"mal:episode:1:1\"]}",
                "cleaned_seed.jsonl line 1: page mal:episode:1:1 is an episode page, but a \
                 cleaned seed lists only work pages",
            ),
            (
                "{\"source_pages\":[\"mal:anime:1\"]}\n{\"source_pages\":[\"mal:anime:1\"]}",
                "cleaned_seed.jsonl line 2: source page mal:anime:1 is also a source page of \
                 line 1; a page is the source of one work only",
            ),
        ];
        for (seed_text, expected_message) in refused_cases {
            let refused_message = read_seed_lines("cleaned_seed.jsonl", seed_text)
                .expect_err("refused seed")
                .to_string();
            assert!(
                refused_message.starts_with(expected_message),
                "{refused_message:?} must start with {expected_message:?}"
            );
        }
    }

    #[test]
    fn check_file_sha256_changed_file_names_both_hashes() {
        assert_eq!(
            check_file_sha256("plan.jsonl", b"", &compute_sha256_hex(b"")),
            Ok(())
        );
        let error = check_file_sha256("plan.jsonl", b"changed", &compute_sha256_hex(b""))
            .expect_err("changed file");
        assert!(error.is_hash_mismatch());
        assert!(error.to_string().starts_with(&format!(
            "plan.jsonl has SHA-256 {}, but the load expects {}",
            compute_sha256_hex(b"changed"),
            compute_sha256_hex(b"")
        )));
    }

    #[test]
    fn read_plan_items_reads_written_range_and_refuses_short_file() {
        let plan_items = vec![
            build_refresh_item(build_work_id(1), true),
            build_refresh_item(build_work_id(2), false),
            SeedLoadPlanItem::Delete {
                anime_id: build_work_id(3),
                merged_into_anime_id: build_work_id(2),
            },
        ];
        let plan_bytes = write_plan_lines(&plan_items).expect("written plan");
        let plan_text = std::str::from_utf8(&plan_bytes).expect("UTF-8 plan");
        assert_eq!(
            read_plan_items("plan.jsonl", plan_text, 1, 2).expect("plan range"),
            plan_items[1..].to_vec()
        );
        let truncated_error =
            read_plan_items("plan.jsonl", plan_text, 2, 2).expect_err("short plan");
        assert!(truncated_error.is_truncated_plan());
        assert_eq!(
            truncated_error.to_string(),
            "plan.jsonl ends before item 3; the load asked for items 2 to 3"
        );
        let malformed_plan_error = read_plan_items("plan.jsonl", "{\"step\":\"unknown\"}\n", 0, 1)
            .expect_err("unknown plan item");
        assert!(malformed_plan_error.is_malformed_plan());
        assert!(
            malformed_plan_error
                .to_string()
                .starts_with("plan.jsonl line 1 is not a plan item")
        );
        let malformed_seed_error =
            read_seed_lines("cleaned_seed.jsonl", "{\"source_pages\":[]}").expect_err("bad seed");
        assert!(malformed_seed_error.is_malformed_seed());

        let (first_batch, first_consumed) =
            parse_plan_lines_prefix("plan.jsonl", plan_text, 0, 2).expect("first batch");
        assert_eq!(first_batch, plan_items[..2].to_vec());
        let (second_batch, second_consumed) = parse_plan_lines_prefix(
            "plan.jsonl",
            &plan_text[usize::try_from(first_consumed).expect("offset fits")..],
            2,
            1,
        )
        .expect("second batch");
        assert_eq!(second_batch, plan_items[2..].to_vec());
        assert_eq!(
            first_consumed + second_consumed,
            u64::try_from(plan_bytes.len()).expect("len fits")
        );

        // Multibyte UTF-8 slug and missing trailing newline advance byte offsets accurately.
        let utf8_item = SeedLoadPlanItem::Create(NewAnime {
            anime_id: build_work_id(4),
            source_pages: vec![
                "anime_planet:anime:kaguya-sama-♥-2"
                    .parse()
                    .expect("valid page key"),
            ],
            partial_source_pages: Vec::new(),
        });
        let utf8_bytes = write_plan_lines(std::slice::from_ref(&utf8_item)).expect("utf8 plan");
        let utf8_no_trailing_nl = std::str::from_utf8(&utf8_bytes)
            .expect("utf8 text")
            .trim_end_matches('\n');
        let (parsed_utf8, consumed_utf8) =
            parse_plan_lines_prefix("plan.jsonl", utf8_no_trailing_nl, 0, 1)
                .expect("parse utf8 item without trailing newline");
        assert_eq!(parsed_utf8, vec![utf8_item]);
        assert_eq!(
            consumed_utf8,
            u64::try_from(utf8_no_trailing_nl.len()).expect("len fits")
        );

        let truncated_prefix =
            parse_plan_lines_prefix("plan.jsonl", utf8_no_trailing_nl, 0, 2).expect_err("short");
        assert!(truncated_prefix.is_truncated_plan());
    }

    #[test]
    fn seed_load_error_predicates_match_each_error_kind_exclusively() {
        let hash_err = SeedLoadError::hash_mismatch("changed");
        assert!(hash_err.is_hash_mismatch());
        assert!(!hash_err.is_malformed_seed());
        assert!(!hash_err.is_malformed_plan());
        assert!(!hash_err.is_truncated_plan());
        assert!(!hash_err.is_plan_serialization());

        let seed_err = read_seed_lines("seed.jsonl", "{").expect_err("bad seed");
        assert!(seed_err.is_malformed_seed());
        assert!(!seed_err.is_hash_mismatch());

        let plan_err = parse_plan_lines_prefix("plan.jsonl", "{}\n", 0, 1).expect_err("bad plan");
        assert!(plan_err.is_malformed_plan());
        assert!(!plan_err.is_truncated_plan());

        let trunc_err = parse_plan_lines_prefix("plan.jsonl", "", 0, 1).expect_err("truncated");
        assert!(trunc_err.is_truncated_plan());
        assert!(!trunc_err.is_malformed_plan());
    }
}

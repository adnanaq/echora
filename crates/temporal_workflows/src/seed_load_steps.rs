//! The seed load's activity bodies: plan, apply a run of plan items, start refreshes.
//!
//! Each body reads its file from the seed store and checks its hash before using it, so a
//! cleaned seed or plan rewritten during a load stops the load instead of being applied. Every
//! step is safe to repeat: `CreateAnime` skips stored works, `RelinkPages` skips links already
//! in place, a delete of a work already gone counts as done, and a refresh start joins a
//! running refresh.

use std::collections::BTreeSet;

use echora_domain::{EntityType, PageKey};
use object_store::path::Path as StorePath;
use object_store::{ObjectStore, ObjectStoreExt as _};
use tracing::{Level, event};
use uuid::Uuid;

use crate::activities::MAX_ABORTED_RETRIES_PER_ATTEMPT;
use crate::ports::{PortError, SeedLoadDataPort, UpdateServicePorts};
use crate::refresh_types::{RefreshTarget, RefreshTrigger, StartEntityWorkflowsInput};
use crate::seed_load_plan::{
    SeedLoadError, build_seed_load_plan, check_file_sha256, compute_sha256_hex, read_plan_items,
    read_seed_lines, write_plan_lines,
};
use crate::seed_load_types::{
    AnimePageOwner, ApplySeedLoadItemsInput, DeleteAnimeAttempt, NewAnime,
    PAGE_OWNER_LOOKUP_BATCH_SIZE, PlanSeedLoadInput, SEED_LOAD_PLAN_KEY, SeedLoadPlan,
    SeedLoadPlanItem,
};

/// Turns a refused seed or plan into a non-retryable error, since retrying reads the same bytes.
fn refuse_file(error: SeedLoadError) -> PortError {
    PortError::non_retryable(error.to_string()).with_source(error)
}

/// Reads a whole file from the seed store and checks its SHA-256.
///
/// # Errors
///
/// Returns a non-retryable [`PortError`] when the key is missing, the file is not UTF-8 or its
/// hash differs, or a retryable one when the store cannot be reached.
async fn read_checked_file(
    store: &dyn ObjectStore,
    key: &str,
    expected_sha256: &str,
) -> Result<String, PortError> {
    let location = StorePath::from(key);
    let file_bytes = match store.get(&location).await {
        Ok(get_result) => get_result.bytes().await,
        Err(err) => Err(err),
    }
    .map_err(|err| {
        if matches!(err, object_store::Error::NotFound { .. }) {
            PortError::non_retryable(format!(
                "the seed store has no {key}; check the key the load was started with"
            ))
            .with_source(err)
        } else {
            PortError::retryable(format!("the seed store cannot read {key}: {err}"))
                .with_source(err)
        }
    })?;
    check_file_sha256(key, &file_bytes, expected_sha256).map_err(refuse_file)?;
    String::from_utf8(file_bytes.to_vec()).map_err(|err| {
        PortError::non_retryable(format!("{key} is not UTF-8 text: {err}")).with_source(err)
    })
}

/// Reads the cleaned seed, decides the plan and writes it to the seed store.
///
/// Looks up the stored owners of every page the seed lists in batches of
/// [`PAGE_OWNER_LOOKUP_BATCH_SIZE`], so no request holds the whole seed.
///
/// # Errors
///
/// Returns a non-retryable [`PortError`] for a missing, changed or malformed seed, and the
/// port's errors for failed lookups or a failed write.
pub(crate) async fn plan_seed_load(
    ports: &UpdateServicePorts,
    input: PlanSeedLoadInput,
) -> Result<SeedLoadPlan, PortError> {
    let (seed_load_data, seed_store) = ports.seed_load()?;
    let seed_text = read_checked_file(seed_store, &input.seed_key, &input.seed_sha256).await?;
    let seed_lines = read_seed_lines(&input.seed_key, &seed_text).map_err(refuse_file)?;

    let listed_pages: BTreeSet<PageKey> = seed_lines
        .iter()
        .flat_map(|seed_line| {
            seed_line
                .source_pages
                .iter()
                .chain(&seed_line.partial_source_pages)
        })
        .cloned()
        .collect();
    let page_owners = read_page_owners(seed_load_data, &listed_pages).await?;

    let plan_items = build_seed_load_plan(&seed_lines, &page_owners, Uuid::now_v7);
    let plan_bytes = write_plan_lines(&plan_items).map_err(refuse_file)?;
    let plan = summarize_plan(&plan_items, compute_sha256_hex(&plan_bytes));
    seed_store
        .put(&StorePath::from(SEED_LOAD_PLAN_KEY), plan_bytes.into())
        .await
        .map_err(|err| {
            PortError::retryable(format!(
                "the seed store cannot write {SEED_LOAD_PLAN_KEY}: {err}"
            ))
            .with_source(err)
        })?;
    event!(
        name: "update_service.seed_load.plan_written",
        Level::INFO,
        seed.key = %input.seed_key,
        plan.create_count = plan.create_count,
        plan.relink_count = plan.relink_count,
        plan.delete_count = plan.delete_count,
        plan.refresh_count = plan.refresh_count,
        "planned {{plan.create_count}} creates, {{plan.relink_count}} relinks, \
         {{plan.delete_count}} deletes and {{plan.refresh_count}} refreshes for {{seed.key}}",
    );
    Ok(plan)
}

/// Reads every stored link the plan needs, of the listed pages and of the touched works.
///
/// The listed pages give the works the seed touches. Those works' other source pages, the ones
/// the seed no longer lists, matter too, since a work holds one source page per provider, a
/// held page no line lists may have been renamed, and a work left with no source page is
/// deleted. So their source pages are listed, and the links of the unlisted ones are read as
/// well, which also gives the partial holders a rename must refresh. Every request is a batch
/// of at most [`PAGE_OWNER_LOOKUP_BATCH_SIZE`] pages or works.
async fn read_page_owners(
    seed_load_data: &dyn SeedLoadDataPort,
    listed_pages: &BTreeSet<PageKey>,
) -> Result<Vec<AnimePageOwner>, PortError> {
    let mut page_owners = find_owners_in_batches(seed_load_data, listed_pages).await?;
    let touched_works: Vec<Uuid> = page_owners
        .iter()
        .filter(|page_owner| !page_owner.is_partial_source)
        .map(|page_owner| page_owner.anime_id)
        .collect::<BTreeSet<Uuid>>()
        .into_iter()
        .collect();
    let mut unlisted_pages: BTreeSet<PageKey> = BTreeSet::new();
    for work_batch in touched_works.chunks(PAGE_OWNER_LOOKUP_BATCH_SIZE) {
        unlisted_pages.extend(
            seed_load_data
                .list_anime_source_pages(work_batch.to_vec())
                .await?
                .into_iter()
                .map(|source_page| source_page.page_key)
                .filter(|page_key| !listed_pages.contains(page_key)),
        );
    }
    page_owners.extend(find_owners_in_batches(seed_load_data, &unlisted_pages).await?);
    Ok(page_owners)
}

/// Looks up the stored links of `page_keys` in batches of [`PAGE_OWNER_LOOKUP_BATCH_SIZE`].
async fn find_owners_in_batches(
    seed_load_data: &dyn SeedLoadDataPort,
    page_keys: &BTreeSet<PageKey>,
) -> Result<Vec<AnimePageOwner>, PortError> {
    let page_keys: Vec<PageKey> = page_keys.iter().cloned().collect();
    let mut page_owners = Vec::new();
    for page_batch in page_keys.chunks(PAGE_OWNER_LOOKUP_BATCH_SIZE) {
        page_owners.extend(
            seed_load_data
                .find_anime_page_owners(page_batch.to_vec())
                .await?,
        );
    }
    Ok(page_owners)
}

/// Counts the items of each step of a plan.
fn summarize_plan(plan_items: &[SeedLoadPlanItem], plan_sha256: String) -> SeedLoadPlan {
    let mut plan = SeedLoadPlan {
        plan_key: SEED_LOAD_PLAN_KEY.to_owned(),
        plan_sha256,
        create_count: 0,
        relink_count: 0,
        delete_count: 0,
        refresh_count: 0,
    };
    for plan_item in plan_items {
        let step_count = match plan_item {
            SeedLoadPlanItem::Create(_) => &mut plan.create_count,
            SeedLoadPlanItem::Relink { .. } => &mut plan.relink_count,
            SeedLoadPlanItem::Delete { .. } => &mut plan.delete_count,
            SeedLoadPlanItem::Refresh { .. } => &mut plan.refresh_count,
        };
        *step_count = step_count.saturating_add(1);
    }
    plan
}

/// Reads the run of plan items `input` names, after checking the plan's hash.
async fn read_item_run(
    ports: &UpdateServicePorts,
    input: &ApplySeedLoadItemsInput,
) -> Result<Vec<SeedLoadPlanItem>, PortError> {
    let (_, seed_store) = ports.seed_load()?;
    let plan_text = read_checked_file(seed_store, &input.plan_key, &input.plan_sha256).await?;
    read_plan_items(
        &input.plan_key,
        &plan_text,
        input.first_item,
        input.item_count,
    )
    .map_err(refuse_file)
}

/// Applies a run of create, relink or delete items; returns how many it applied.
///
/// Creates go in one `CreateAnime` request, each relink item is one `RelinkPages` request, and
/// each delete reads the work's version with `LoadAnime` right before `DeleteAnime`.
///
/// # Errors
///
/// Returns a non-retryable [`PortError`] for a changed plan or a refresh item in the run, and
/// the port's errors for failed requests.
pub(crate) async fn apply_seed_load_items(
    ports: &UpdateServicePorts,
    input: ApplySeedLoadItemsInput,
) -> Result<u32, PortError> {
    let plan_items = read_item_run(ports, &input).await?;
    let (seed_load_data, _) = ports.seed_load()?;
    let mut new_works: Vec<NewAnime> = Vec::new();
    for plan_item in plan_items {
        match plan_item {
            SeedLoadPlanItem::Create(new_work) => new_works.push(new_work),
            SeedLoadPlanItem::Relink {
                page_moves,
                page_renames,
            } => {
                seed_load_data
                    .relink_pages(page_moves, page_renames)
                    .await?;
            }
            SeedLoadPlanItem::Delete {
                anime_id,
                merged_into_anime_id,
            } => delete_merged_work(seed_load_data, anime_id, merged_into_anime_id).await?,
            SeedLoadPlanItem::Refresh { anime_id, .. } => {
                return Err(PortError::non_retryable(format!(
                    "{} item {} refreshes work {anime_id}, but this run applies creates, \
                     relinks and deletes; refreshes start in their own runs",
                    input.plan_key, input.first_item
                )));
            }
        }
    }
    if !new_works.is_empty() {
        seed_load_data.create_anime(new_works).await?;
    }
    Ok(input.item_count)
}

/// Deletes a work merged into another, reading its version right before the delete.
///
/// `CreateAnime` and `RelinkPages` raise the version of a work whose relation comes to point at
/// a different work, so the plan cannot know it. A work already gone counts as deleted, which
/// covers a retry whose first answer was lost.
async fn delete_merged_work(
    seed_load_data: &dyn SeedLoadDataPort,
    anime_id: Uuid,
    merged_into_anime_id: Uuid,
) -> Result<(), PortError> {
    for _ in 0..MAX_ABORTED_RETRIES_PER_ATTEMPT {
        let Some(version) = seed_load_data.load_anime_version(anime_id).await? else {
            return Ok(());
        };
        match seed_load_data
            .delete_anime(anime_id, version, merged_into_anime_id)
            .await?
        {
            DeleteAnimeAttempt::Deleted => return Ok(()),
            DeleteAnimeAttempt::VersionConflict => {}
        }
    }
    Err(PortError::retryable(format!(
        "work {anime_id} changed version {MAX_ABORTED_RETRIES_PER_ATTEMPT} times while being \
         deleted into {merged_into_anime_id}; the activity retries"
    )))
}

/// Starts the refreshes of a run of refresh items; returns how many started.
///
/// New works get a plain start. Stored works get `merge_requested` with signal-with-start, so a
/// refresh already running merges their changed pages.
///
/// # Errors
///
/// Returns a non-retryable [`PortError`] for a changed plan or a non-refresh item in the run,
/// and the starter's errors for failed starts.
pub(crate) async fn start_seed_load_refreshes(
    ports: &UpdateServicePorts,
    input: ApplySeedLoadItemsInput,
) -> Result<usize, PortError> {
    let plan_items = read_item_run(ports, &input).await?;
    let mut refresh_starts = Vec::new();
    let mut merge_requests = Vec::new();
    for plan_item in plan_items {
        let SeedLoadPlanItem::Refresh {
            anime_id,
            is_new_work,
        } = plan_item
        else {
            return Err(PortError::non_retryable(format!(
                "{} item {} is not a refresh, but this run starts refreshes only",
                input.plan_key, input.first_item
            )));
        };
        let refresh_target = RefreshTarget::new(EntityType::Anime, anime_id);
        if is_new_work {
            refresh_starts.push(refresh_target);
        } else {
            merge_requests.push(refresh_target);
        }
    }
    ports
        .starter()
        .start_entity_workflows(StartEntityWorkflowsInput {
            refresh_starts,
            merge_requests,
            trigger: RefreshTrigger::Seed,
            ..StartEntityWorkflowsInput::default()
        })
        .await
}

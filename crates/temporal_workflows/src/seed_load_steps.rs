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
use object_store::{GetOptions, ObjectStore, ObjectStoreExt as _};
use tracing::{Level, event};
use uuid::Uuid;

use crate::activities::MAX_ABORTED_RETRIES_PER_ATTEMPT;
use crate::ports::{PortError, SeedLoadDataPort, UpdateServicePorts};
use crate::refresh_types::{RefreshTarget, RefreshTrigger, StartEntityWorkflowsInput};
use crate::seed_load_plan::{
    SeedLoadError, build_seed_load_plan, check_file_sha256, compute_sha256_hex,
    parse_plan_lines_prefix, read_seed_lines, write_plan_lines,
};
use crate::seed_load_types::{
    AnimePageOwner, ApplySeedLoadItemsInput, ApplySeedLoadItemsOutput, DeleteAnimeAttempt,
    NewAnime, PAGE_OWNER_LOOKUP_BATCH_SIZE, PlanSeedLoadInput, SEED_LOAD_PLAN_KEY, SeedLoadPlan,
    SeedLoadPlanItem, StartSeedLoadRefreshesOutput,
};

/// Byte window read per conditional range request when scanning the plan sequentially.
///
/// One 500-item batch averages ~140 KiB, so 256 KiB completes nearly every batch in one read
/// while growing automatically if a large connected relink spans a chunk boundary.
const PLAN_RANGE_CHUNK_BYTES: u64 = 256 * 1024;

/// Turns a refused seed or plan into a non-retryable error, since retrying reads the same bytes.
fn refuse_file(error: SeedLoadError) -> PortError {
    PortError::non_retryable(error.into_message())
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
    let file_bytes = fetch_file_bytes(store, key).await?;
    check_file_sha256(key, &file_bytes, expected_sha256).map_err(refuse_file)?;
    decode_file_text(key, file_bytes)
}

/// Fetches a whole file from the seed store.
///
/// # Errors
///
/// Returns a non-retryable [`PortError`] when the key is missing, or a retryable one when the
/// store cannot be reached.
async fn fetch_file_bytes(store: &dyn ObjectStore, key: &str) -> Result<Vec<u8>, PortError> {
    let fetched_bytes = match store.get(&StorePath::from(key)).await {
        Ok(get_result) => get_result.bytes().await.map(Vec::from),
        Err(err) => Err(err),
    };
    fetched_bytes.map_err(|err| {
        if matches!(err, object_store::Error::NotFound { .. }) {
            PortError::non_retryable(format!(
                "the seed store has no {key}; check the key the load was started with"
            ))
            .with_source(err)
        } else {
            PortError::retryable(format!("the seed store cannot read {key}: {err}"))
                .with_source(err)
        }
    })
}

/// Decodes a fetched file as UTF-8 text, refusing it non-retryably when it is not.
fn decode_file_text(key: &str, file_bytes: Vec<u8>) -> Result<String, PortError> {
    String::from_utf8(file_bytes).map_err(|err| {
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
    let plan_sha256 = compute_sha256_hex(&plan_bytes);
    let put_result = seed_store
        .put(&StorePath::from(SEED_LOAD_PLAN_KEY), plan_bytes.into())
        .await
        .map_err(|err| {
            PortError::retryable(format!(
                "the seed store cannot write {SEED_LOAD_PLAN_KEY}: {err}"
            ))
            .with_source(err)
        })?;
    let plan = summarize_plan(&plan_items, plan_sha256, put_result.e_tag);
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
    let mut missing_unlisted_pages: BTreeSet<PageKey> = BTreeSet::new();
    for work_batch in touched_works.chunks(PAGE_OWNER_LOOKUP_BATCH_SIZE) {
        for source_page in seed_load_data
            .list_anime_source_pages(work_batch.to_vec())
            .await?
        {
            if !listed_pages.contains(&source_page.page_key) {
                if source_page.is_missing_or_dead {
                    missing_unlisted_pages.insert(source_page.page_key.clone());
                }
                page_owners.push(source_page);
            }
        }
    }
    // Only missing/dead unlisted pages can be renamed, so only their partial holders need a lookup.
    for partial_owner in find_owners_in_batches(seed_load_data, &missing_unlisted_pages).await? {
        if partial_owner.is_partial_source {
            page_owners.push(partial_owner);
        }
    }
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
fn summarize_plan(
    plan_items: &[SeedLoadPlanItem],
    plan_sha256: String,
    plan_etag: Option<String>,
) -> SeedLoadPlan {
    let mut plan = SeedLoadPlan {
        plan_key: SEED_LOAD_PLAN_KEY.to_owned(),
        plan_sha256,
        plan_etag,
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

/// Builds the non-retryable error for a plan file that changed after the load wrote it.
///
/// The operator never passes the plan's hash, so the error asks for a new load, which plans
/// again, rather than for a different hash. `current_sha256` is `None` when the changed file
/// could not be read back.
fn refuse_changed_plan(
    key: &str,
    current_sha256: Option<&str>,
    expected_sha256: &str,
) -> PortError {
    let current_hash_text = current_sha256.map_or_else(String::new, |sha256| {
        format!(" now has SHA-256 {sha256} and")
    });
    refuse_file(SeedLoadError::hash_mismatch(format!(
        "{key}{current_hash_text} changed since the load wrote it with SHA-256 \
         {expected_sha256}; start the load again, which writes a new plan"
    )))
}

/// Maps an `ETag` precondition failure to the changed-plan error.
///
/// Names both hashes when the current plan bytes can be read back.
async fn report_changed_plan(
    store: &dyn ObjectStore,
    key: &str,
    expected_sha256: &str,
) -> PortError {
    let current_sha256 = match store.get(&StorePath::from(key)).await {
        Ok(get_result) => get_result
            .bytes()
            .await
            .ok()
            .map(|current_bytes| compute_sha256_hex(&current_bytes)),
        Err(_) => None,
    };
    refuse_changed_plan(key, current_sha256.as_deref(), expected_sha256)
}

/// Reads one conditional range chunk from `location`, appending it to `buffer`.
///
/// Returns `Ok(None)` when `cursor` is at or past EOF, otherwise `Ok(Some((bytes_read, newlines,
/// file_size)))`.
async fn read_plan_range_chunk(
    store: &dyn ObjectStore,
    location: &StorePath,
    input: &ApplySeedLoadItemsInput,
    expected_etag: &str,
    cursor: u64,
    buffer: &mut Vec<u8>,
) -> Result<Option<(usize, usize, u64)>, PortError> {
    let options = GetOptions::new()
        .with_range(Some(cursor..cursor.saturating_add(PLAN_RANGE_CHUNK_BYTES)))
        .with_if_match(Some(expected_etag.to_owned()));
    let get_result = match store.get_opts(location, options).await {
        Ok(result) => result,
        Err(object_store::Error::Precondition { .. }) => {
            return Err(report_changed_plan(store, &input.plan_key, &input.plan_sha256).await);
        }
        Err(object_store::Error::NotFound { .. }) => {
            return Err(PortError::non_retryable(format!(
                "the seed store has no {}; check the key the load was started with",
                input.plan_key
            )));
        }
        Err(err) => {
            // Every object_store backend rejects start >= size as a range error; confirm via
            // head on this rare error path so a truncated plan fails non-retryably.
            if let Ok(meta) = store.head(location).await
                && cursor >= meta.size
            {
                return Ok(None);
            }
            return Err(PortError::retryable(format!(
                "the seed store cannot read {}: {err}",
                input.plan_key
            ))
            .with_source(err));
        }
    };
    let file_size = get_result.meta.size;
    let chunk_bytes = get_result.bytes().await.map_err(|err| {
        PortError::retryable(format!(
            "the seed store cannot read {}: {err}",
            input.plan_key
        ))
        .with_source(err)
    })?;
    let newlines = chunk_bytes
        .split(|&byte| byte == b'\n')
        .count()
        .saturating_sub(1);
    let bytes_read = chunk_bytes.len();
    buffer.extend_from_slice(&chunk_bytes);
    Ok(Some((bytes_read, newlines, file_size)))
}

/// Reads `item_count` plan items starting at `input.byte_offset` with conditional range GETs.
async fn read_item_run_by_range(
    store: &dyn ObjectStore,
    input: &ApplySeedLoadItemsInput,
    expected_etag: &str,
) -> Result<(Vec<SeedLoadPlanItem>, u64), PortError> {
    let location = StorePath::from(input.plan_key.as_str());
    let wanted_lines = usize::try_from(input.item_count).unwrap_or(usize::MAX);
    let mut buffer = Vec::new();
    let mut cursor = input.byte_offset;
    let mut newline_count = 0usize;

    while newline_count < wanted_lines {
        let Some((bytes_read, newlines, file_size)) =
            read_plan_range_chunk(store, &location, input, expected_etag, cursor, &mut buffer)
                .await?
        else {
            break;
        };
        newline_count = newline_count.saturating_add(newlines);
        cursor = cursor.saturating_add(u64::try_from(bytes_read).unwrap_or(u64::MAX));
        if cursor >= file_size || bytes_read == 0 {
            break;
        }
    }

    let slice_text = String::from_utf8(buffer).map_err(|err| {
        PortError::non_retryable(format!("{} is not UTF-8 text: {err}", input.plan_key))
            .with_source(err)
    })?;
    let (plan_items, bytes_consumed) = parse_plan_lines_prefix(
        &input.plan_key,
        &slice_text,
        input.first_item,
        input.item_count,
    )
    .map_err(refuse_file)?;
    Ok((plan_items, input.byte_offset.saturating_add(bytes_consumed)))
}

/// Reads the run of plan items `input` names, returning the items and the next byte offset.
async fn read_item_run(
    ports: &UpdateServicePorts,
    input: &ApplySeedLoadItemsInput,
) -> Result<(Vec<SeedLoadPlanItem>, u64), PortError> {
    if input.item_count == 0 {
        return Ok((Vec::new(), input.byte_offset));
    }
    let (_, seed_store) = ports.seed_load()?;
    if let Some(expected_etag) = input.plan_etag.as_deref() {
        return read_item_run_by_range(seed_store, input, expected_etag).await;
    }
    let plan_text = read_plan_file(seed_store, &input.plan_key, &input.plan_sha256).await?;
    let plan_slice = plan_text.get(byte_offset_index(input)?..).ok_or_else(|| {
        PortError::non_retryable(format!(
            "{} has {} bytes, but the load continues from byte {}",
            input.plan_key,
            plan_text.len(),
            input.byte_offset
        ))
    })?;
    let (plan_items, bytes_consumed) = parse_plan_lines_prefix(
        &input.plan_key,
        plan_slice,
        input.first_item,
        input.item_count,
    )
    .map_err(refuse_file)?;
    Ok((plan_items, input.byte_offset.saturating_add(bytes_consumed)))
}

/// Converts the run's byte offset into an index into the plan text.
fn byte_offset_index(input: &ApplySeedLoadItemsInput) -> Result<usize, PortError> {
    usize::try_from(input.byte_offset).map_err(|err| {
        PortError::non_retryable(format!(
            "{} byte offset {} does not fit in memory on this worker",
            input.plan_key, input.byte_offset
        ))
        .with_source(err)
    })
}

/// Reads the whole plan file and checks its SHA-256 against the written one.
///
/// Used only when the store gives no `ETag` for conditional range reads.
///
/// # Errors
///
/// Returns a non-retryable [`PortError`] when the key is missing, the plan changed or is not
/// UTF-8, or a retryable one when the store cannot be reached.
async fn read_plan_file(
    store: &dyn ObjectStore,
    key: &str,
    expected_sha256: &str,
) -> Result<String, PortError> {
    let plan_bytes = fetch_file_bytes(store, key).await?;
    let current_sha256 = compute_sha256_hex(&plan_bytes);
    if !current_sha256.eq_ignore_ascii_case(expected_sha256) {
        return Err(refuse_changed_plan(
            key,
            Some(&current_sha256),
            expected_sha256,
        ));
    }
    decode_file_text(key, plan_bytes)
}

/// Applies a run of create, relink or delete items; returns how many it applied and next offset.
///
/// Creates go in one `CreateAnime` request, each relink item is one `RelinkPages` request, and
/// each delete reads the work's version right before `DeleteAnime`.
///
/// # Errors
///
/// Returns a non-retryable [`PortError`] for a changed plan or a refresh item in the run, and
/// the port's errors for failed requests.
pub(crate) async fn apply_seed_load_items(
    ports: &UpdateServicePorts,
    input: ApplySeedLoadItemsInput,
) -> Result<ApplySeedLoadItemsOutput, PortError> {
    let (plan_items, next_byte_offset) = read_item_run(ports, &input).await?;
    let (seed_load_data, _) = ports.seed_load()?;
    let mut new_works: Vec<NewAnime> = Vec::new();
    for plan_item in plan_items {
        match plan_item {
            SeedLoadPlanItem::Create(new_work) => new_works.push(new_work),
            SeedLoadPlanItem::Relink {
                page_moves,
                page_renames,
                create_anime_ids,
            } => {
                seed_load_data
                    .relink_pages(page_moves, page_renames, create_anime_ids)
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
    Ok(ApplySeedLoadItemsOutput {
        items_applied: input.item_count,
        next_byte_offset,
    })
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
) -> Result<StartSeedLoadRefreshesOutput, PortError> {
    let (plan_items, next_byte_offset) = read_item_run(ports, &input).await?;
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
    let refreshes_started = ports
        .starter()
        .start_entity_workflows(StartEntityWorkflowsInput {
            refresh_starts,
            merge_requests,
            trigger: RefreshTrigger::Seed,
            ..StartEntityWorkflowsInput::default()
        })
        .await?;
    Ok(StartSeedLoadRefreshesOutput {
        refreshes_started,
        next_byte_offset,
    })
}

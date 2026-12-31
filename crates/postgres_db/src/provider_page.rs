//! Provider page storage, body compression and decompression, and dead-page tracking.

use std::collections::{BTreeMap, HashSet};
use std::io::{Read as _, Write as _};
use std::num::NonZero;
use std::sync::LazyLock;
use std::{panic, thread};

use chrono::{DateTime, TimeDelta, Utc};
use echora_domain::{ApprovalKind, EntityType, KeyError, PageKey};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use sha2::{Digest as _, Sha256};
use sqlx::{PgPool, Postgres, Transaction};
use tokio::sync::Semaphore;
#[cfg(feature = "test-util")]
use tokio::sync::SemaphorePermit;
use tokio::task::spawn_blocking;
use tracing::Level;

use url::Url;
use uuid::Uuid;

use crate::Error;
use crate::anime::LoadedSourcePage;
use crate::approval::ApprovalDecision;
use crate::error::ErrorKind;

/// Minimum consecutive 404 observations required before a page is considered dead.
const MIN_NOT_FOUND_OBSERVATIONS: i32 = 2;

/// Minimum elapsed time since the first 404 before a page is considered dead.
const MIN_MISSING_DURATION: TimeDelta = TimeDelta::days(1);

/// Furthest a fetch time may lie ahead of the database's clock.
///
/// A fetch stamped later than this counts as the newest answer and would block every
/// real fetch of the page after it, so it is refused. Five minutes covers the clock
/// drift between a fetching worker and the database without letting a wrong clock
/// through.
const MAX_FETCH_CLOCK_AHEAD: TimeDelta = TimeDelta::minutes(5);

/// Largest page body, in decompressed bytes, that is stored or loaded.
///
/// Gzip can shrink a body about a thousandfold, so a small damaged or hostile one could
/// otherwise use up the service's memory. The limit must be at least the gRPC server's message
/// limit, or a body `StorePage` accepted could never be loaded again. Every load holds each of
/// its bodies in memory, so a higher value also raises the memory one load can use.
pub const MAX_PAGE_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Limits how many page body jobs run at once to the number of CPUs.
///
/// The jobs only compute, so more of them would share the same CPUs and hold more bodies in
/// memory. Tokio's own limit of 512 blocking threads is far too high for that.
static PAGE_BODY_JOBS: LazyLock<Semaphore> =
    LazyLock::new(|| Semaphore::new(count_available_cpus()));

/// Counts the CPUs this process may use, or one when the system does not say.
fn count_available_cpus() -> usize {
    thread::available_parallelism().map_or(1, NonZero::get)
}

/// Takes the permit of every page body job, so no job starts until the returned guard drops.
///
/// For tests of what waits for a job. The permits belong to the whole process, so call it only
/// from a test binary whose other tests can wait too.
///
/// # Examples
///
/// ```
/// # use postgres_db::hold_page_body_jobs;
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() {
/// let held_jobs = hold_page_body_jobs().await;
/// // A load that has a body to decompress now waits.
/// drop(held_jobs);
/// # }
/// ```
///
/// # Panics
///
/// Panics when the number of CPUs does not fit a `u32`.
#[cfg(feature = "test-util")]
#[expect(
    clippy::expect_used,
    reason = "a CPU count fits, and acquire fails only on a closed semaphore"
)]
pub async fn hold_page_body_jobs() -> SemaphorePermit<'static> {
    let job_count = u32::try_from(count_available_cpus()).expect("a CPU count fits a u32");
    PAGE_BODY_JOBS
        .acquire_many(job_count)
        .await
        .expect("the semaphore of page body jobs is never closed")
}

/// A provider page with its URL.
///
/// A merge chooses the URL of each page its entity holds; a save that only names a page
/// passes the URL its merge reported, which the page keeps until its holder chooses one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageSource {
    /// The page's provider, entity type and address.
    pub page_key: PageKey,
    /// The page's URL, a provider-reported one with its slug when known, or `None` when no
    /// URL is known, such as a known episode's page whose URL is not stored.
    pub source: Option<Url>,
    /// The title the page's provider gives it (a character's name for a character page), or
    /// `None` when unknown.
    pub title: Option<String>,
}

/// Records the URL and title of each page an entity holds as a source, where they changed.
///
/// A page's URL and title depend only on the page, so they are stored once on
/// `provider_page`. The entity that holds a page as its source chooses them and replaces what
/// is stored; a save that only names the page fills them while they are empty, through
/// [`record_referenced_page_sources`]. A URL or title given as `None` keeps the stored one,
/// since the merge did not learn it this time. A page given here that the entity does not
/// hold as a source is left unchanged. The owned page rows
/// are locked in key order before the update, so two saves of one entity cannot deadlock.
///
/// Call it before the entity's own row is locked: every writer locks pages first, as
/// `StorePage` does.
///
/// # Errors
///
/// Returns an invalid-argument error when a page key is for another kind of entity or is
/// given twice, or a database error when the update fails.
pub(crate) async fn record_page_sources(
    tx: &mut Transaction<'_, Postgres>,
    entity_type: EntityType,
    entity_id: Uuid,
    page_sources: &[PageSource],
) -> Result<(), Error> {
    if page_sources.is_empty() {
        return Ok(());
    }
    let mut seen_page_keys = HashSet::with_capacity(page_sources.len());
    for page_source in page_sources {
        let page_key = &page_source.page_key;
        let page_label = format!(
            "{}:{}:{}",
            page_key.provider(),
            page_key.entity_type(),
            page_key.address()
        );
        if page_key.entity_type() != entity_type {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "page source {page_label} is not a {entity_type} page"
            ))));
        }
        if !seen_page_keys.insert(page_key) {
            return Err(Error::new(ErrorKind::InvalidArgument(format!(
                "page source {page_label} is given twice"
            ))));
        }
    }

    let providers: Vec<String> = page_sources
        .iter()
        .map(|page_source| page_source.page_key.provider().as_str().to_owned())
        .collect();
    let addresses: Vec<String> = page_sources
        .iter()
        .map(|page_source| page_source.page_key.address().as_str().to_owned())
        .collect();
    let sources: Vec<Option<&str>> = page_sources
        .iter()
        .map(|page_source| page_source.source.as_ref().map(Url::as_str))
        .collect();
    let titles: Vec<Option<&str>> = page_sources
        .iter()
        .map(|page_source| page_source.title.as_deref())
        .collect();

    sqlx::query!(
        r#"
        WITH given AS (
            SELECT given.provider, $2::text AS entity_type, given.address, given.source,
                   given.title
            FROM unnest($3::text[], $4::text[], $5::text[], $6::text[])
                 AS given(provider, address, source, title)
        ),
        owned AS (
            SELECT page.provider, page.entity_type, page.address
            FROM provider_page page
            JOIN given USING (provider, entity_type, address)
            WHERE ($2 = 'anime' AND EXISTS (
                      SELECT 1 FROM anime_source link
                      WHERE link.anime_id = $1
                        AND link.provider = page.provider
                        AND link.entity_type = page.entity_type
                        AND link.address = page.address))
               OR ($2 = 'episode' AND EXISTS (
                      SELECT 1 FROM episode_source link
                      WHERE link.episode_id = $1
                        AND link.provider = page.provider
                        AND link.entity_type = page.entity_type
                        AND link.address = page.address))
               OR ($2 = 'character' AND EXISTS (
                      SELECT 1 FROM character_source link
                      WHERE link.character_id = $1
                        AND link.provider = page.provider
                        AND link.entity_type = page.entity_type
                        AND link.address = page.address))
            ORDER BY page.provider, page.entity_type, page.address
            FOR NO KEY UPDATE OF page
        )
        UPDATE provider_page page
        SET source = coalesce(given.source, page.source),
            title = coalesce(given.title, page.title)
        FROM given
        JOIN owned USING (provider, entity_type, address)
        WHERE page.provider = given.provider
          AND page.entity_type = given.entity_type
          AND page.address = given.address
          AND (page.source IS DISTINCT FROM coalesce(given.source, page.source)
               OR page.title IS DISTINCT FROM coalesce(given.title, page.title))
        "#,
        entity_id,
        entity_type.as_str(),
        &providers,
        &addresses,
        &sources as &[Option<&str>],
        &titles as &[Option<&str>]
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// The URL and title a save gives for one page it names.
#[derive(Debug, Default)]
pub(crate) struct NamedPageDetails<'a> {
    /// The longest URL given for the page.
    pub(crate) source: Option<&'a str>,
    /// The first title given for the page.
    pub(crate) title: Option<&'a str>,
}

/// Collects the URL and title given for each named page, in key order.
///
/// Several entries can name one page through different spellings of its URL. The longest
/// keeps the provider's slug, the same choice the merges make for an entity's own pages, and
/// the first title given is kept. The sorted keys give every writer one row order. A page
/// given with neither is left out. Provider pages are keyed by their [`PageKey`], and manga
/// pages by their provider and external ID.
pub(crate) fn collect_named_page_details<'a, K: Ord>(
    named_pages: impl IntoIterator<Item = (K, NamedPageDetails<'a>)>,
) -> BTreeMap<K, NamedPageDetails<'a>> {
    let mut details_by_page: BTreeMap<K, NamedPageDetails<'a>> = BTreeMap::new();
    for (page_key, named_details) in named_pages {
        if named_details.source.is_none() && named_details.title.is_none() {
            continue;
        }
        let page_details = details_by_page.entry(page_key).or_default();
        if named_details.source.map(str::len) > page_details.source.map(str::len) {
            page_details.source = named_details.source;
        }
        page_details.title = page_details.title.or(named_details.title);
    }
    details_by_page
}

/// Records the URL and title of each named page, where none is stored.
///
/// A relation, an appearance or an episode's character names a page by its key, and the
/// merge reports the URL it came from. Storing that URL lets a read show the link before
/// any entity holds the page. The entity that later holds the page replaces it with the URL
/// its own merge chooses, through [`record_page_sources`].
///
/// Only missing page rows are inserted. `ON CONFLICT DO NOTHING` alone would wait for another
/// save's uncommitted change to a stored row, and two saves that each change their own page and
/// name the other's would then deadlock. It stays for a page another save adds at the same
/// moment, and the rows are added in key order, so two saves adding the same pages wait for each
/// other in one order.
///
/// An empty URL or title is filled only on rows locked with `SKIP LOCKED`: a row another save
/// holds is skipped, since that save is the page's holder or another save filling the same URL.
/// The save therefore never waits on a stored page row another save holds.
///
/// A skipped URL can stay missing for a while. When a page moves to another episode while the
/// first episode is being saved, that save holds the row and then fails its version check, so
/// neither save stores the URL. The move requests a merge of the page's new episode, which does.
///
/// # Errors
///
/// Returns a database error when the insert or the update fails.
pub(crate) async fn record_referenced_page_sources<'a>(
    tx: &mut Transaction<'_, Postgres>,
    named_page_sources: impl IntoIterator<Item = &'a PageSource>,
) -> Result<(), Error> {
    let details_by_page =
        collect_named_page_details(named_page_sources.into_iter().map(|page_source| {
            (
                &page_source.page_key,
                NamedPageDetails {
                    source: page_source.source.as_ref().map(Url::as_str),
                    title: page_source.title.as_deref(),
                },
            )
        }));
    if details_by_page.is_empty() {
        return Ok(());
    }
    let mut providers = Vec::with_capacity(details_by_page.len());
    let mut entity_types = Vec::with_capacity(details_by_page.len());
    let mut addresses = Vec::with_capacity(details_by_page.len());
    let mut sources = Vec::with_capacity(details_by_page.len());
    let mut titles = Vec::with_capacity(details_by_page.len());
    for (page_key, page_details) in details_by_page {
        providers.push(page_key.provider().as_str());
        entity_types.push(page_key.entity_type().as_str());
        addresses.push(page_key.address().as_str());
        sources.push(page_details.source);
        titles.push(page_details.title);
    }

    sqlx::query!(
        r#"
        WITH named AS (
            SELECT named.provider, named.entity_type, named.address, named.source,
                   named.title
            FROM unnest($1::text[], $2::text[], $3::text[], $4::text[], $5::text[])
                 AS named(provider, entity_type, address, source, title)
        ),
        added AS (
            INSERT INTO provider_page (provider, entity_type, address, source, title)
            SELECT named.provider, named.entity_type, named.address, named.source, named.title
            FROM named
            WHERE NOT EXISTS (
                SELECT 1 FROM provider_page stored_page
                WHERE stored_page.provider = named.provider
                  AND stored_page.entity_type = named.entity_type
                  AND stored_page.address = named.address
            )
            ORDER BY named.provider, named.entity_type, named.address
            ON CONFLICT (provider, entity_type, address) DO NOTHING
        ),
        unnamed AS (
            SELECT page.provider, page.entity_type, page.address
            FROM provider_page page
            JOIN named USING (provider, entity_type, address)
            WHERE (page.source IS NULL AND named.source IS NOT NULL)
               OR (page.title IS NULL AND named.title IS NOT NULL)
            ORDER BY page.provider, page.entity_type, page.address
            FOR NO KEY UPDATE OF page SKIP LOCKED
        )
        UPDATE provider_page page
        SET source = coalesce(page.source, named.source),
            title = coalesce(page.title, named.title)
        FROM named
        JOIN unnamed USING (provider, entity_type, address)
        WHERE page.provider = named.provider
          AND page.entity_type = named.entity_type
          AND page.address = named.address
        "#,
        &providers as &[&str],
        &entity_types as &[&str],
        &addresses as &[&str],
        &sources as &[Option<&str>],
        &titles as &[Option<&str>]
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Parses the text columns of a stored page link into a checked page key.
///
/// # Errors
///
/// Returns the key error for an unknown provider or entity type, or for an address the
/// provider's rules refuse. The caller names the entity holding the page.
pub(crate) fn parse_page_key(
    provider: &str,
    entity_type: &str,
    address: &str,
) -> Result<PageKey, KeyError> {
    PageKey::new(provider.parse()?, entity_type.parse()?, address)
}

/// One raw provider response belonging to a fetched page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageResponse {
    /// Logical request name (for example `"main"` or `"characters"`).
    pub request_name: String,
    /// MIME content type returned by the provider.
    pub content_type: String,
    /// Uncompressed response body bytes received from the provider.
    pub body: Vec<u8>,
}

/// Outcome of attempting to fetch a provider page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchOutcome {
    /// Page fetched successfully with one or more responses.
    Success {
        /// Uncompressed responses received for the page.
        responses: Vec<PageResponse>,
    },
    /// Provider returned an explicit not-found response.
    NotFound {
        /// Whether reaching the dead threshold requires human review.
        ///
        /// When `true`, an approval request is enqueued instead of automatically
        /// setting `is_dead = true`.
        require_review: bool,
    },
    /// Fetch failed due to a transient error.
    Failed,
}

/// Observed result of scraping a provider page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageObservation {
    /// Target provider page key.
    pub page_key: PageKey,
    /// Timestamp when the fetch occurred.
    pub observed_at: DateTime<Utc>,
    /// Outcome recorded during the fetch.
    pub outcome: FetchOutcome,
}

/// Result returned after recording a page observation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecordOutcome {
    /// Whether stored response content or dead status changed.
    pub has_changed: bool,
}

#[derive(Debug)]
struct ExistingPageRow {
    fetched_at: Option<DateTime<Utc>>,
    is_dead: bool,
    missing_since: Option<DateTime<Utc>>,
    missing_last_at: Option<DateTime<Utc>>,
    missing_answers: i32,
    responses_hash: Option<String>,
    fetch_failed_at: Option<DateTime<Utc>>,
}

/// A page response with its body compressed, as `provider_page_response` stores it.
#[derive(Debug)]
pub(crate) struct CompressedResponse {
    pub(crate) request_name: String,
    pub(crate) content_type: String,
    pub(crate) compressed_body: Vec<u8>,
}

/// A stored page read inside a transaction, for [`decompress_pages`] once that has ended.
#[derive(Debug)]
pub(crate) struct CompressedPage {
    pub(crate) page_key: PageKey,
    pub(crate) fetched_at: DateTime<Utc>,
    pub(crate) is_dead: bool,
    pub(crate) is_not_found: bool,
    pub(crate) responses: Vec<CompressedResponse>,
}

#[derive(Debug)]
enum PreparedOutcome {
    Success {
        responses_hash: String,
        responses: Vec<CompressedResponse>,
    },
    NotFound {
        require_review: bool,
    },
    Failed,
}

/// Reports whether `observed_at` is no newer than any answer already stored for the page.
///
/// A retried or late fetch then never replaces newer data.
fn is_stale_observation(
    existing_page: Option<&ExistingPageRow>,
    observed_at: DateTime<Utc>,
) -> bool {
    existing_page
        .and_then(|row| {
            [
                row.fetched_at,
                row.missing_since,
                row.missing_last_at,
                row.fetch_failed_at,
            ]
            .into_iter()
            .flatten()
            .max()
        })
        .is_some_and(|latest| observed_at.timestamp_micros() <= latest.timestamp_micros())
}

/// Computes a deterministic SHA-256 hex digest over uncompressed `responses`.
///
/// Responses are sorted by `request_name` before hashing so input slice order
/// does not affect the resulting digest.
fn compute_responses_hash(responses: &[PageResponse]) -> String {
    let mut ordered: Vec<&PageResponse> = responses.iter().collect();
    ordered.sort_by(|left, right| left.request_name.cmp(&right.request_name));

    let mut hasher = Sha256::new();
    for response in ordered {
        hasher.update((response.request_name.len() as u64).to_be_bytes());
        hasher.update(response.request_name.as_bytes());
        hasher.update((response.content_type.len() as u64).to_be_bytes());
        hasher.update(response.content_type.as_bytes());
        hasher.update((response.body.len() as u64).to_be_bytes());
        hasher.update(&response.body);
    }

    format!("{:x}", hasher.finalize())
}

/// Compresses a response body with gzip, as it is stored.
///
/// # Examples
///
/// ```
/// # use postgres_db::compress_page_body;
/// let compressed_body = compress_page_body(&[0; 1000]);
/// assert!(compressed_body.len() < 100);
/// ```
///
/// # Panics
///
/// Panics only on a bug in the gzip encoder, since writing into memory cannot fail.
#[must_use]
#[expect(
    clippy::expect_used,
    reason = "a gzip encoder writing into a Vec has no I/O that can fail"
)]
pub fn compress_page_body(body: &[u8]) -> Vec<u8> {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
    encoder
        .write_all(body)
        .expect("gzip encoder writing into memory cannot fail");
    encoder
        .finish()
        .expect("gzip encoder finishing into memory cannot fail")
}

/// Decompresses the stored gzip body of response `request_name` of page `page_key`.
///
/// The last four bytes of a gzip body declare its decompressed length. Reserving that length once
/// keeps the body from growing, which would hold several times its size in memory. A damaged or
/// hostile body can declare any length, so no more than [`MAX_PAGE_BODY_BYTES`] is reserved and
/// nothing past the reserved length is kept.
///
/// # Errors
///
/// Returns a corrupt-data error naming the response and the page when the body is not valid
/// gzip, or decompresses to more than it declares or more than [`MAX_PAGE_BODY_BYTES`].
fn decompress_page_body(
    compressed_body: &[u8],
    request_name: &str,
    page_key: &PageKey,
) -> Result<Vec<u8>, Error> {
    let name_body = || format!("body of response {request_name:?} of page {page_key}");
    let build_decoder_error = |err| Error::corrupt_data_with_source(name_body(), err);
    let declared_length = compressed_body
        .last_chunk()
        .map_or(0, |length_bytes| u32::from_le_bytes(*length_bytes) as usize);
    let readable_length = declared_length.min(MAX_PAGE_BODY_BYTES);

    let mut body = Vec::with_capacity(readable_length);
    let mut decoder = GzDecoder::new(compressed_body);
    decoder
        .by_ref()
        .take(readable_length as u64)
        .read_to_end(&mut body)
        .map_err(build_decoder_error)?;
    // The decoder compares the checksum and the length only when it is read past the last byte.
    let excess_length = decoder.read(&mut [0; 1]).map_err(build_decoder_error)?;
    if excess_length > 0 {
        let exceeded_length = if declared_length > MAX_PAGE_BODY_BYTES {
            format!("{MAX_PAGE_BODY_BYTES} bytes")
        } else {
            format!("the {declared_length} bytes it declares")
        };
        return Err(Error::new(ErrorKind::CorruptData {
            message: format!(
                "{}: decompresses to more than {exceeded_length}",
                name_body()
            ),
            source: None,
        }));
    }
    Ok(body)
}

/// Runs `job` on a blocking thread once `job_permits` has a permit free.
///
/// A blocking job cannot be stopped once it runs, so it holds its permit itself. A caller that
/// gives up, such as a request past its time limit, then never lets another job start early.
///
/// # Panics
///
/// Panics when `job` panics, with the same payload.
#[expect(
    clippy::expect_used,
    reason = "acquire fails only on a closed semaphore, and none is ever closed"
)]
async fn run_page_body_job<JobOutput: Send + 'static>(
    job_permits: &'static Semaphore,
    job: impl FnOnce() -> JobOutput + Send + 'static,
) -> JobOutput {
    let permit = job_permits
        .acquire()
        .await
        .expect("the semaphore of page body jobs is never closed");
    let job_handle = spawn_blocking(move || {
        let _permit = permit;
        job()
    });
    match job_handle.await {
        Ok(job_output) => job_output,
        // Nothing aborts the job, so it can only have panicked.
        Err(join_error) => panic::resume_unwind(join_error.into_panic()),
    }
}

/// Decompresses the responses of `pages`, keeping the order of the pages and their responses.
///
/// Call it after the transaction that read the pages has ended, so no connection waits for it.
/// Pages without a response need no job, so an entity that has none loads while every permit
/// is taken.
///
/// # Errors
///
/// Returns a corrupt-data error naming the response and the page when a body is not valid gzip
/// or decompresses to more than [`MAX_PAGE_BODY_BYTES`].
pub(crate) async fn decompress_pages(
    pages: Vec<CompressedPage>,
) -> Result<Vec<LoadedSourcePage>, Error> {
    let has_responses = pages.iter().any(|page| !page.responses.is_empty());
    let decompress_each = move || pages.into_iter().map(decompress_page).collect();
    if has_responses {
        run_page_body_job(&PAGE_BODY_JOBS, decompress_each).await
    } else {
        decompress_each()
    }
}

/// Decompresses the responses of one page.
///
/// # Errors
///
/// Returns a corrupt-data error when a body cannot be decompressed.
fn decompress_page(page: CompressedPage) -> Result<LoadedSourcePage, Error> {
    let responses = page
        .responses
        .into_iter()
        .map(|response| {
            let body = decompress_page_body(
                &response.compressed_body,
                &response.request_name,
                &page.page_key,
            )?;
            Ok(PageResponse {
                request_name: response.request_name,
                content_type: response.content_type,
                body,
            })
        })
        .collect::<Result<_, Error>>()?;
    Ok(LoadedSourcePage {
        page_key: page.page_key,
        fetched_at: page.fetched_at,
        is_dead: page.is_dead,
        is_not_found: page.is_not_found,
        responses,
    })
}

/// Checks a fetch outcome, then hashes and compresses its responses.
///
/// # Errors
///
/// Returns an invalid-argument error for a successful fetch with no responses, a blank
/// request name or content type, a repeated request name, or a body over
/// [`MAX_PAGE_BODY_BYTES`].
async fn prepare_outcome(outcome: FetchOutcome) -> Result<PreparedOutcome, Error> {
    match outcome {
        FetchOutcome::Success { responses } => {
            if responses.is_empty() {
                return Err(Error::new(ErrorKind::InvalidArgument(
                    "successful fetch outcome must contain at least one response".to_owned(),
                )));
            }

            let mut seen_names = HashSet::with_capacity(responses.len());
            for response in &responses {
                if response.request_name.is_empty() || response.content_type.is_empty() {
                    return Err(Error::new(ErrorKind::InvalidArgument(
                        "page response request_name and content_type must not be empty".to_owned(),
                    )));
                }
                if !seen_names.insert(response.request_name.as_str()) {
                    return Err(Error::new(ErrorKind::InvalidArgument(format!(
                        "duplicate page response request_name: {:?}",
                        response.request_name
                    ))));
                }
                if response.body.len() > MAX_PAGE_BODY_BYTES {
                    return Err(Error::new(ErrorKind::InvalidArgument(format!(
                        "body of page response {:?} has {} bytes, expected at most \
                         {MAX_PAGE_BODY_BYTES}",
                        response.request_name,
                        response.body.len()
                    ))));
                }
            }

            let prepared_success = run_page_body_job(&PAGE_BODY_JOBS, move || {
                let responses_hash = compute_responses_hash(&responses);
                let compressed_responses = responses
                    .into_iter()
                    .map(|response| CompressedResponse {
                        compressed_body: compress_page_body(&response.body),
                        request_name: response.request_name,
                        content_type: response.content_type,
                    })
                    .collect();
                PreparedOutcome::Success {
                    responses_hash,
                    responses: compressed_responses,
                }
            })
            .await;
            Ok(prepared_success)
        }
        FetchOutcome::NotFound { require_review } => {
            Ok(PreparedOutcome::NotFound { require_review })
        }
        FetchOutcome::Failed => Ok(PreparedOutcome::Failed),
    }
}

/// Records what one fetch of a provider page found.
///
/// - A fetch no newer than the page's stored answers changes nothing, so a retried or late
///   fetch never replaces newer data.
/// - A successful fetch stores the responses, and counts as a change only when their hash
///   differs from the stored one.
/// - A "not found" answer keeps the stored responses. Two answers a day apart open a
///   `dead_page` review, or mark the page dead when the provider needs no review.
/// - A failed fetch counts one more failure since the last success.
///
/// A change raises the version of every entity built from the page and requests its merge,
/// so a merge that loaded before the change starts again.
///
/// # Examples
///
/// ```no_run
/// # use chrono::Utc;
/// # use sqlx::PgPool;
/// # use echora_domain::{EntityType, PageKey, Provider};
/// # use postgres_db::{FetchOutcome, PageObservation, PageResponse, record_page_observation};
/// # async fn example(pool: &PgPool) -> Result<(), Box<dyn std::error::Error>> {
/// let page_key = PageKey::new(Provider::Mal, EntityType::Anime, "21")?;
///
/// // A fetch that failed every attempt only counts the failure: nothing changed.
/// let failed_fetch = PageObservation {
///     page_key: page_key.clone(),
///     observed_at: Utc::now(),
///     outcome: FetchOutcome::Failed,
/// };
/// assert!(!record_page_observation(pool, failed_fetch).await?.has_changed);
///
/// // The first successful fetch stores the page's responses, which is a change.
/// let first_success = PageObservation {
///     page_key: page_key.clone(),
///     observed_at: Utc::now(),
///     outcome: FetchOutcome::Success {
///         responses: vec![PageResponse {
///             request_name: "main".to_owned(),
///             content_type: "application/json".to_owned(),
///             body: br#"{"id":21}"#.to_vec(),
///         }],
///     },
/// };
/// assert!(record_page_observation(pool, first_success).await?.has_changed);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error for a fetch time more than five minutes ahead of the
/// database's clock, for a successful fetch with no responses, a blank request name or
/// content type, a repeated request name, or a body over [`MAX_PAGE_BODY_BYTES`], and a
/// database error when a query fails.
pub async fn record_page_observation(
    pool: &PgPool,
    observation: PageObservation,
) -> Result<RecordOutcome, Error> {
    let prepared_outcome = prepare_outcome(observation.outcome).await?;

    let mut tx = pool.begin().await?;
    let transaction_time = crate::read_transaction_time(&mut tx).await?;
    if observation.observed_at > transaction_time + MAX_FETCH_CLOCK_AHEAD {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "fetch time {} is later than the database clock {transaction_time}",
            observation.observed_at
        ))));
    }
    let existing_page = lock_existing_page(&mut tx, &observation.page_key).await?;

    if is_stale_observation(existing_page.as_ref(), observation.observed_at) {
        return Ok(RecordOutcome { has_changed: false });
    }

    let record_outcome = match prepared_outcome {
        PreparedOutcome::NotFound { require_review } => {
            record_not_found(
                &mut tx,
                &observation.page_key,
                observation.observed_at,
                require_review,
                existing_page.as_ref(),
            )
            .await?
        }
        PreparedOutcome::Failed => {
            record_fetch_failure(&mut tx, &observation.page_key, observation.observed_at).await?
        }
        PreparedOutcome::Success {
            responses_hash,
            responses,
        } => {
            record_success(
                &mut tx,
                &observation.page_key,
                observation.observed_at,
                &responses_hash,
                responses,
                existing_page.as_ref(),
            )
            .await?
        }
    };

    if record_outcome.has_changed {
        queue_page_owners_for_merge(&mut tx, &observation.page_key).await?;
    }

    tx.commit().await?;
    Ok(record_outcome)
}

/// Raises the version of every entity built from `page_key` and requests its merge.
///
/// A merge that loaded before the page changed then fails its version check and starts again.
/// - A work page queues the work that holds it as a source page.
/// - An episode page queues the episode that owns it.
/// - A character page queues the character that owns it.
///
/// Returns the IDs of the queued entities, which all have the page's entity type.
///
/// # Errors
///
/// Returns a database error when an update fails.
async fn queue_page_owners_for_merge(
    tx: &mut Transaction<'_, Postgres>,
    page_key: &PageKey,
) -> Result<Vec<Uuid>, Error> {
    let provider = page_key.provider().as_str();
    let entity_type = page_key.entity_type().as_str();
    let address = page_key.address().as_str();
    let queued_entity_ids = match page_key.entity_type() {
        EntityType::Anime => {
            sqlx::query_scalar!(
                r#"
                UPDATE anime
                SET version = version + 1,
                    merge_requested_at = COALESCE(merge_requested_at, now())
                WHERE id IN (
                    SELECT anime_id
                    FROM anime_source
                    WHERE provider = $1 AND entity_type = $2 AND address = $3
                )
                  AND deleted_at IS NULL
                RETURNING id
                "#,
                provider,
                entity_type,
                address,
            )
            .fetch_all(&mut **tx)
            .await?
        }
        EntityType::Episode => {
            sqlx::query_scalar!(
                r#"
                UPDATE episode
                SET version = version + 1,
                    merge_requested_at = COALESCE(merge_requested_at, now())
                WHERE id IN (
                    SELECT episode_id
                    FROM episode_source
                    WHERE provider = $1 AND entity_type = $2 AND address = $3
                )
                  AND deleted_at IS NULL
                RETURNING id
                "#,
                provider,
                entity_type,
                address,
            )
            .fetch_all(&mut **tx)
            .await?
        }
        EntityType::Character => {
            sqlx::query_scalar!(
                r#"
                UPDATE character
                SET version = version + 1,
                    merge_requested_at = COALESCE(merge_requested_at, now())
                WHERE id IN (
                    SELECT character_id
                    FROM character_source
                    WHERE provider = $1 AND entity_type = $2 AND address = $3
                )
                  AND deleted_at IS NULL
                RETURNING id
                "#,
                provider,
                entity_type,
                address,
            )
            .fetch_all(&mut **tx)
            .await?
        }
    };
    Ok(queued_entity_ids)
}

/// Marks a page dead as a reviewer approved, and requests a merge of every entity built from it.
///
/// Returns the IDs of those entities, which all have the page's entity type.
///
/// # Errors
///
/// Returns a database error when a query fails.
pub(crate) async fn mark_page_dead(
    tx: &mut Transaction<'_, Postgres>,
    page_key: &PageKey,
) -> Result<Vec<Uuid>, Error> {
    sqlx::query!(
        "UPDATE provider_page
         SET is_dead = TRUE
         WHERE provider = $1 AND entity_type = $2 AND address = $3",
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
    )
    .execute(&mut **tx)
    .await?;
    queue_page_owners_for_merge(tx, page_key).await
}

/// Starts a page's "not found" count again, as a reviewer who rejected its death asked.
///
/// `missing_last_at` is kept, so a late retry of an answer already counted stays stale and
/// never counts as a new one.
///
/// # Errors
///
/// Returns a database error when the update fails.
pub(crate) async fn reset_missing_answers(
    tx: &mut Transaction<'_, Postgres>,
    page_key: &PageKey,
) -> Result<(), Error> {
    sqlx::query!(
        "UPDATE provider_page
         SET missing_since = NULL, missing_answers = 0
         WHERE provider = $1 AND entity_type = $2 AND address = $3",
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Locks a page key exclusively until this transaction ends.
///
/// The lock also covers a page not stored yet, so two first fetches cannot race.
///
/// # Errors
///
/// Returns a database error when the query fails.
pub(crate) async fn lock_page_key(
    tx: &mut Transaction<'_, Postgres>,
    page_key: &PageKey,
) -> Result<(), Error> {
    sqlx::query!(
        "SELECT pg_advisory_xact_lock(hashtextextended($1 || ':' || $2 || ':' || $3, 0))",
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Locks a page key for this transaction and reads the stored page, if any.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn lock_existing_page(
    tx: &mut Transaction<'_, Postgres>,
    page_key: &PageKey,
) -> Result<Option<ExistingPageRow>, Error> {
    lock_page_key(tx, page_key).await?;

    let row = sqlx::query_as!(
        ExistingPageRow,
        "SELECT fetched_at, is_dead, missing_since, missing_last_at, missing_answers, responses_hash, fetch_failed_at
         FROM provider_page
         WHERE provider = $1 AND entity_type = $2 AND address = $3
         FOR UPDATE",
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
    )
    .fetch_optional(&mut **tx)
    .await?;

    Ok(row)
}

/// Records a provider's "not found" answer for a page and keeps its responses.
///
/// - Two answers at least a day apart reach the dead threshold.
/// - With review required, reaching the threshold opens a `dead_page` approval request.
/// - Without review, reaching the threshold marks the page dead, and approves a request still
///   open from before the provider's review was turned off.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn record_not_found(
    tx: &mut Transaction<'_, Postgres>,
    page_key: &PageKey,
    observed_at: DateTime<Utc>,
    require_review: bool,
    existing_page: Option<&ExistingPageRow>,
) -> Result<RecordOutcome, Error> {
    let missing_since = existing_page
        .and_then(|row| row.missing_since)
        .unwrap_or(observed_at);
    let not_found_count = existing_page.map_or(1, |row| row.missing_answers.saturating_add(1));
    let elapsed = observed_at.signed_duration_since(missing_since);
    let reached_dead_threshold =
        not_found_count >= MIN_NOT_FOUND_OBSERVATIONS && elapsed >= MIN_MISSING_DURATION;

    let was_dead = existing_page.is_some_and(|row| row.is_dead);
    let next_is_dead = if reached_dead_threshold && !require_review {
        true
    } else {
        was_dead
    };

    sqlx::query!(
        "INSERT INTO provider_page (
             provider, entity_type, address, is_dead, missing_since, missing_last_at, missing_answers
         )
         VALUES ($1, $2, $3, $4, $5, $6, $7)
         ON CONFLICT (provider, entity_type, address) DO UPDATE SET
             is_dead = EXCLUDED.is_dead,
             missing_since = EXCLUDED.missing_since,
             missing_last_at = EXCLUDED.missing_last_at,
             missing_answers = EXCLUDED.missing_answers",
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
        next_is_dead,
        missing_since,
        observed_at,
        not_found_count,
    )
    .execute(&mut **tx)
    .await?;

    if reached_dead_threshold && require_review && !next_is_dead {
        enqueue_dead_page_approval(tx, page_key).await?;
    } else if next_is_dead && !was_dead {
        close_open_dead_page_approval(tx, page_key, ApprovalDecision::Approved).await?;
    }

    Ok(RecordOutcome {
        has_changed: next_is_dead != was_dead,
    })
}

/// Opens a `dead_page` approval request for a page, unless one is already open.
///
/// The caller holds the page's lock, so no other fetch opens one in between. The unique index
/// on open reviews refuses a second one from a caller that does not.
///
/// # Errors
///
/// Returns a unique-violation error when another transaction opened a review of the page
/// without its lock, and a database error when a query fails.
async fn enqueue_dead_page_approval(
    tx: &mut Transaction<'_, Postgres>,
    page_key: &PageKey,
) -> Result<(), Error> {
    sqlx::query!(
        "WITH opened_request AS (
             INSERT INTO approval_request (kind, created_by)
             SELECT $1, 'postgres_service'
             WHERE NOT EXISTS (
                 SELECT 1 FROM dead_page_review
                 WHERE provider = $2 AND entity_type = $3 AND address = $4
                   AND approval_status = 'open'
             )
             RETURNING id, status
         )
         INSERT INTO dead_page_review (
             approval_request_id, approval_status, provider, entity_type, address
         )
         SELECT id, status, $2, $3, $4 FROM opened_request",
        ApprovalKind::DeadPage.as_str(),
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Closes a page's open `dead_page` approval request with the `decision` a fetch settled.
///
/// A successful fetch rejects it, since the page is not dead. A "not found" answer that marks
/// the page dead without review approves it. A reviewer's later decision is then refused.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn close_open_dead_page_approval(
    tx: &mut Transaction<'_, Postgres>,
    page_key: &PageKey,
    decision: ApprovalDecision,
) -> Result<(), Error> {
    // The foreign key copies the new status to the review.
    sqlx::query!(
        "UPDATE approval_request request
         SET status = $4, decided_by = 'postgres_service', decided_at = now()
         FROM dead_page_review review
         WHERE review.approval_request_id = request.id
           AND review.provider = $1
           AND review.entity_type = $2
           AND review.address = $3
           AND review.approval_status = 'open'",
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
        decision.as_str(),
    )
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Records a fetch that failed every attempt, counting failures since the last success.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn record_fetch_failure(
    tx: &mut Transaction<'_, Postgres>,
    page_key: &PageKey,
    observed_at: DateTime<Utc>,
) -> Result<RecordOutcome, Error> {
    sqlx::query!(
        "INSERT INTO provider_page (
             provider, entity_type, address, fetch_failed_at, fetch_failures
         )
         VALUES ($1, $2, $3, $4, 1)
         ON CONFLICT (provider, entity_type, address) DO UPDATE SET
             fetch_failed_at = EXCLUDED.fetch_failed_at,
             fetch_failures = provider_page.fetch_failures + 1",
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
        observed_at,
    )
    .execute(&mut **tx)
    .await?;

    Ok(RecordOutcome { has_changed: false })
}

/// Stores a successful fetch, replacing the responses when their hash changed.
///
/// The fetch clears the page's missing state and failure count, and rejects an open
/// `dead_page` request.
///
/// # Errors
///
/// Returns a database error when a query fails.
async fn record_success(
    tx: &mut Transaction<'_, Postgres>,
    page_key: &PageKey,
    observed_at: DateTime<Utc>,
    responses_hash: &str,
    responses: Vec<CompressedResponse>,
    existing_page: Option<&ExistingPageRow>,
) -> Result<RecordOutcome, Error> {
    let responses_changed =
        existing_page.and_then(|row| row.responses_hash.as_deref()) != Some(responses_hash);
    let was_dead = existing_page.is_some_and(|row| row.is_dead);
    let has_changed = responses_changed || was_dead;

    sqlx::query!(
        "INSERT INTO provider_page (
             provider, entity_type, address, fetched_at, is_dead,
             missing_since, missing_last_at, missing_answers, responses_hash,
             fetch_failed_at, fetch_failures
         )
         VALUES ($1, $2, $3, $4, FALSE, NULL, NULL, 0, $5, NULL, 0)
         ON CONFLICT (provider, entity_type, address) DO UPDATE SET
             fetched_at = EXCLUDED.fetched_at,
             is_dead = FALSE,
             missing_since = NULL,
             missing_last_at = NULL,
             missing_answers = 0,
             responses_hash = EXCLUDED.responses_hash,
             fetch_failed_at = NULL,
             fetch_failures = 0",
        page_key.provider().as_str(),
        page_key.entity_type().as_str(),
        page_key.address().as_str(),
        observed_at,
        responses_hash,
    )
    .execute(&mut **tx)
    .await?;

    if existing_page.is_some_and(|row| row.missing_since.is_some()) {
        close_open_dead_page_approval(tx, page_key, ApprovalDecision::Rejected).await?;
    }

    if responses_changed {
        sqlx::query!(
            "DELETE FROM provider_page_response
             WHERE provider = $1 AND entity_type = $2 AND address = $3",
            page_key.provider().as_str(),
            page_key.entity_type().as_str(),
            page_key.address().as_str(),
        )
        .execute(&mut **tx)
        .await?;

        let mut request_names = Vec::with_capacity(responses.len());
        let mut content_types = Vec::with_capacity(responses.len());
        let mut compressed_bodies = Vec::with_capacity(responses.len());

        for response in responses {
            request_names.push(response.request_name);
            content_types.push(response.content_type);
            compressed_bodies.push(response.compressed_body);
        }

        sqlx::query!(
            "INSERT INTO provider_page_response (
                 provider, entity_type, address, request_name, content_type, body
             )
             SELECT $1, $2, $3, * FROM UNNEST($4::text[], $5::text[], $6::bytea[])",
            page_key.provider().as_str(),
            page_key.entity_type().as_str(),
            page_key.address().as_str(),
            &request_names,
            &content_types,
            &compressed_bodies,
        )
        .execute(&mut **tx)
        .await?;
    }

    tracing::event!(
        name: "postgres_db.provider_page.recorded",
        Level::DEBUG,
        page.provider = %page_key.provider(),
        page.entity_type = page_key.entity_type().as_str(),
        page.address = %page_key.address(),
        page.has_changed = has_changed,
        "recorded provider page {{page.provider}}:{{page.entity_type}}:{{page.address}}",
    );

    Ok(RecordOutcome { has_changed })
}

#[cfg(test)]
mod tests {
    use std::pin::pin;
    use std::sync::mpsc;
    use std::time::Duration;

    use echora_domain::Provider;
    use tokio::time::timeout;

    use super::*;

    /// Long enough for a blocked call to show.
    const BLOCKED_WAIT: Duration = Duration::from_secs(1);

    /// Far longer than a call that is not blocked ever takes.
    const UNBLOCKED_LIMIT: Duration = Duration::from_secs(30);

    #[test]
    fn collect_named_page_details_keeps_longest_url_first_title_and_skips_empty_pages() {
        let page_source =
            |provider, address: &str, source: Option<&str>, title: Option<&str>| PageSource {
                page_key: PageKey::new(provider, EntityType::Anime, address).unwrap(),
                source: source.map(|url| Url::parse(url).unwrap()),
                title: title.map(str::to_owned),
            };
        let named_page_sources = [
            page_source(
                Provider::Mal,
                "2",
                Some("https://myanimelist.net/anime/2"),
                Some("Sequel"),
            ),
            page_source(
                Provider::Mal,
                "2",
                Some("https://myanimelist.net/anime/2/Sequel"),
                Some("Sequel (other list)"),
            ),
            page_source(Provider::AniList, "2", None, Some("Sequel")),
            page_source(Provider::Mal, "3", None, None),
        ];

        let details_by_page =
            collect_named_page_details(named_page_sources.iter().map(|page_source| {
                (
                    &page_source.page_key,
                    NamedPageDetails {
                        source: page_source.source.as_ref().map(Url::as_str),
                        title: page_source.title.as_deref(),
                    },
                )
            }));

        assert_eq!(
            details_by_page
                .iter()
                .map(|(page_key, page_details)| (
                    page_key.provider(),
                    page_key.address().as_str(),
                    page_details.source,
                    page_details.title,
                ))
                .collect::<Vec<_>>(),
            vec![
                (
                    Provider::Mal,
                    "2",
                    Some("https://myanimelist.net/anime/2/Sequel"),
                    Some("Sequel"),
                ),
                (Provider::AniList, "2", None, Some("Sequel")),
            ]
        );
    }

    #[test]
    fn parse_page_key_unreadable_column_returns_matching_key_error() {
        assert_eq!(
            parse_page_key("mal", "episode", "21:1").ok(),
            PageKey::new(echora_domain::Provider::Mal, EntityType::Episode, "21:1").ok()
        );

        let unknown_provider =
            parse_page_key("crunchyroll", "anime", "21").expect_err("unknown provider");
        assert!(unknown_provider.is_unknown_provider());
        let unknown_entity_type =
            parse_page_key("mal", "manga", "21").expect_err("unknown entity type");
        assert!(unknown_entity_type.is_unknown_entity_type());
        for address in ["", "bad", "021"] {
            let invalid_address =
                parse_page_key("mal", "anime", address).expect_err("invalid address");
            assert!(invalid_address.is_invalid_address(), "{address:?}");
        }
    }

    #[tokio::test]
    async fn prepare_outcome_success_invalid_responses_returns_invalid_argument() {
        let main_response = PageResponse {
            request_name: "main".to_owned(),
            content_type: "application/json".to_owned(),
            body: b"{}".to_vec(),
        };
        let unnamed_response = PageResponse {
            request_name: String::new(),
            ..main_response.clone()
        };
        let untyped_response = PageResponse {
            content_type: String::new(),
            ..main_response.clone()
        };

        for invalid_responses in [
            Vec::new(),
            vec![unnamed_response],
            vec![untyped_response],
            vec![main_response.clone(), main_response],
        ] {
            let prepare_error = prepare_outcome(FetchOutcome::Success {
                responses: invalid_responses,
            })
            .await
            .expect_err("invalid responses must be refused");
            assert!(prepare_error.is_invalid_argument());
        }
    }

    #[test]
    fn compute_responses_hash_keeps_fixed_hash_and_ignores_order() {
        let main_response = PageResponse {
            request_name: "main".to_owned(),
            content_type: "application/json".to_owned(),
            body: b"{}".to_vec(),
        };
        let characters_response = PageResponse {
            request_name: "characters".to_owned(),
            content_type: "application/json".to_owned(),
            body: b"[]".to_vec(),
        };

        assert_eq!(
            compute_responses_hash(std::slice::from_ref(&main_response)),
            "10adfb9736ff0c549610edd040821b900d0f192a44dac409b4b0c0cd2115e0f3"
        );
        for page_responses in [
            [main_response.clone(), characters_response.clone()],
            [characters_response, main_response],
        ] {
            assert_eq!(
                compute_responses_hash(&page_responses),
                "beb301583193616942cf0a96f161819d0a62720ad94e67223947de4c50425765"
            );
        }
    }

    #[test]
    fn is_stale_observation_checks_all_observation_timestamps() {
        let base_timestamp = Utc::now();
        let existing_page_row = ExistingPageRow {
            fetched_at: Some(base_timestamp),
            is_dead: false,
            missing_since: Some(base_timestamp + TimeDelta::hours(2)),
            missing_last_at: Some(base_timestamp + TimeDelta::hours(4)),
            missing_answers: 1,
            responses_hash: None,
            fetch_failed_at: Some(base_timestamp + TimeDelta::hours(1)),
        };

        assert!(is_stale_observation(
            Some(&existing_page_row),
            base_timestamp + TimeDelta::hours(1),
        ));
        assert!(is_stale_observation(
            Some(&existing_page_row),
            base_timestamp + TimeDelta::hours(4),
        ));
        assert!(!is_stale_observation(
            Some(&existing_page_row),
            base_timestamp + TimeDelta::hours(5),
        ));
        assert!(!is_stale_observation(None, base_timestamp));
    }

    fn build_page_key() -> PageKey {
        PageKey::new(Provider::Mal, EntityType::Anime, "21").expect("valid page key")
    }

    #[test]
    fn decompress_page_body_damaged_gzip_returns_corrupt_data_keeping_decoder_error() {
        let compressed_body = compress_page_body(b"{\"mal_id\":21}");
        assert_eq!(
            decompress_page_body(&compressed_body, "main", &build_page_key())
                .ok()
                .as_deref(),
            Some(b"{\"mal_id\":21}".as_slice())
        );

        let truncated_body = &compressed_body[..compressed_body.len() - 1];
        let mut wrong_checksum = compressed_body.clone();
        let checksum_start = wrong_checksum.len() - 8;
        wrong_checksum[checksum_start] ^= 0xff;
        for damaged_body in [b"not-gzip".as_slice(), b"", truncated_body, &wrong_checksum] {
            let decode_error = decompress_page_body(damaged_body, "main", &build_page_key())
                .expect_err("the body is damaged");
            assert!(decode_error.is_corrupt_data(), "{damaged_body:?}");
            assert!(decode_error.to_string().starts_with(
                "corrupt stored data: body of response \"main\" of page mal:anime:21: "
            ));
            assert!(
                std::error::Error::source(&decode_error)
                    .is_some_and(<dyn std::error::Error>::is::<std::io::Error>)
            );
        }
    }

    #[test]
    fn decompress_page_body_size_limit_accepts_body_at_limit_and_refuses_one_byte_more() {
        let mut body = vec![0; MAX_PAGE_BODY_BYTES];
        let decompressed_body =
            decompress_page_body(&compress_page_body(&body), "main", &build_page_key())
                .expect("a body at the limit loads");
        assert!(
            decompressed_body == body,
            "the body came back changed, with {} bytes",
            decompressed_body.len()
        );
        assert_eq!(
            decompressed_body.capacity(),
            MAX_PAGE_BODY_BYTES,
            "the body holds no spare memory"
        );

        body.push(0);
        let size_error =
            decompress_page_body(&compress_page_body(&body), "main", &build_page_key())
                .expect_err("the body is one byte too large");
        assert!(size_error.is_corrupt_data(), "{size_error}");
        assert!(
            size_error.to_string().starts_with(
                "corrupt stored data: body of response \"main\" of page mal:anime:21: \
                 decompresses to more than 67108864 bytes"
            ),
            "{size_error}"
        );
        assert!(std::error::Error::source(&size_error).is_none());
    }

    #[test]
    fn decompress_page_body_wrong_declared_length_returns_corrupt_data() {
        let mut compressed_body = compress_page_body(b"{\"mal_id\":21}");
        let length_start = compressed_body.len() - 4;
        for (declared_length, expected_reason) in [
            (0_u32, "decompresses to more than the 0 bytes it declares"),
            (12, "decompresses to more than the 12 bytes it declares"),
            (14, "corrupt gzip stream does not have a matching checksum"),
            (
                u32::MAX,
                "corrupt gzip stream does not have a matching checksum",
            ),
        ] {
            compressed_body[length_start..].copy_from_slice(&declared_length.to_le_bytes());
            let length_error = decompress_page_body(&compressed_body, "main", &build_page_key())
                .expect_err("the declared length is wrong");
            assert!(length_error.is_corrupt_data(), "{length_error}");
            assert!(
                length_error.to_string().contains(expected_reason),
                "expected {expected_reason:?} in {length_error}"
            );
        }
    }

    #[tokio::test]
    async fn run_page_body_job_dropped_caller_keeps_permit_until_job_ends() {
        static JOB_PERMITS: Semaphore = Semaphore::const_new(1);
        let (started_sender, started_receiver) = tokio::sync::oneshot::channel();
        let (release_sender, release_receiver) = mpsc::channel::<()>();
        let first_caller = tokio::spawn(run_page_body_job(&JOB_PERMITS, move || {
            started_sender.send(()).expect("the test waits for the job");
            release_receiver.recv().expect("the test releases the job");
        }));
        started_receiver.await.expect("the first job starts");
        first_caller.abort();
        assert!(
            first_caller
                .await
                .expect_err("the caller is aborted")
                .is_cancelled()
        );

        let mut second_job = pin!(run_page_body_job(&JOB_PERMITS, || "second"));
        timeout(BLOCKED_WAIT, &mut second_job)
            .await
            .expect_err("the first job still holds the only permit");

        release_sender.send(()).expect("the first job still runs");
        let second_output = timeout(UNBLOCKED_LIMIT, second_job)
            .await
            .expect("the first job gave its permit back");
        assert_eq!(second_output, "second");
    }

    #[tokio::test]
    async fn run_page_body_job_panicking_job_panics_in_caller_and_returns_permit() {
        static JOB_PERMITS: Semaphore = Semaphore::const_new(1);
        let caller_error = tokio::spawn(run_page_body_job(&JOB_PERMITS, || {
            panic!("the encoder failed");
        }))
        .await
        .expect_err("the job panics");

        let panic_payload = caller_error.into_panic();
        assert_eq!(
            panic_payload.downcast_ref::<&str>(),
            Some(&"the encoder failed")
        );
        assert_eq!(JOB_PERMITS.available_permits(), 1);
    }
}

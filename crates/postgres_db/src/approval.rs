//! Reviewers' decisions on approval requests, applied as they are recorded.
//!
//! An approval request holds a change that waits for a person. [`decide_approval`] records the
//! decision and applies it in one transaction, so a request never reads as approved while the
//! change it proposed is missing. It decides `dead_page` requests, which
//! [`record_page_observation`](crate::record_page_observation) opens for a page its provider
//! stopped finding.

use echora_domain::{ApprovalKind, EntityType, PageKey};
use sqlx::{PgPool, Postgres, Transaction};
use tracing::Level;
use uuid::Uuid;

use crate::Error;
use crate::error::ErrorKind;
use crate::provider_page::{lock_page_key, mark_page_dead, parse_page_key, reset_missing_answers};

/// What a reviewer decided about an approval request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    /// The proposed change is applied.
    Approved,
    /// The proposed change is dropped.
    Rejected,
}

impl ApprovalDecision {
    /// Returns the `approval_status` lookup value a decided request is stored with.
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Approved => "approved",
            Self::Rejected => "rejected",
        }
    }
}

/// A reviewer's decision on one approval request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecideApprovalInput {
    /// The request to decide.
    pub approval_request_id: i64,
    /// Whether the proposed change is applied or dropped.
    pub decision: ApprovalDecision,
    /// Who decided.
    pub decided_by: String,
    /// The reviewer's reason, kept on the request, or `None` when none was given.
    pub decision_message: Option<String>,
}

/// The entities a decision changed, which need a fresh merge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecideApprovalOutcome {
    /// The entity type of every changed entity.
    pub entity_type: EntityType,
    /// The changed entities, or none when the decision changed no entity.
    pub entity_ids: Vec<Uuid>,
}

/// Records a reviewer's decision on an open approval request and applies it.
///
/// Both happen in one transaction. For a `dead_page` request:
///
/// - Approving marks the page dead, which takes it out of merges and refreshes, raises the
///   version of every entity built from it and requests its merge.
/// - Rejecting starts the page's "not found" count again, so the page is reviewed again only
///   after two new answers a day apart. No entity changes.
///
/// A request is decided once. A second decision is refused, as is one that arrives after a
/// successful fetch closed the request.
///
/// # Examples
///
/// ```no_run
/// # use sqlx::PgPool;
/// # use postgres_db::{ApprovalDecision, DecideApprovalInput, decide_approval};
/// # async fn example(pool: &PgPool) -> Result<(), postgres_db::Error> {
/// let approval = DecideApprovalInput {
///     approval_request_id: 7,
///     decision: ApprovalDecision::Approved,
///     decided_by: "reviewer-1".to_owned(),
///     decision_message: Some("the provider removed the page".to_owned()),
/// };
/// let outcome = decide_approval(pool, &approval).await?;
/// println!("{} entities merge again", outcome.entity_ids.len());
///
/// // The request is no longer open, so the same decision is refused.
/// let repeated_decision = decide_approval(pool, &approval).await;
/// assert!(repeated_decision.is_err_and(|err| err.is_precondition_failed()));
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an invalid-argument error for a blank `decided_by`, a not-found error for an unknown
/// request, a precondition-failed error for a request that is not open or whose kind is not
/// `dead_page`, a corrupt-data error for an unreadable stored kind or page key or a missing
/// review, and a database error when a query fails.
pub async fn decide_approval(
    pool: &PgPool,
    input: &DecideApprovalInput,
) -> Result<DecideApprovalOutcome, Error> {
    if input.decided_by.trim().is_empty() {
        return Err(Error::new(ErrorKind::InvalidArgument(format!(
            "decided_by {:?} must name who decided approval request {}",
            input.decided_by, input.approval_request_id
        ))));
    }

    let mut tx = pool.begin().await?;
    let page_key = read_reviewed_page_key(&mut tx, input.approval_request_id).await?;
    // A fetch locks the page before it closes the page's request, so this does too.
    lock_page_key(&mut tx, &page_key).await?;
    record_decision(&mut tx, input).await?;
    let entity_ids = match input.decision {
        ApprovalDecision::Approved => mark_page_dead(&mut tx, &page_key).await?,
        ApprovalDecision::Rejected => {
            reset_missing_answers(&mut tx, &page_key).await?;
            Vec::new()
        }
    };
    tx.commit().await?;

    tracing::event!(
        name: "postgres_db.approval.decided",
        Level::INFO,
        approval.id = input.approval_request_id,
        approval.decision = input.decision.as_str(),
        approval.entity_count = entity_ids.len(),
        page.provider = %page_key.provider(),
        page.entity_type = page_key.entity_type().as_str(),
        page.address = %page_key.address(),
        "{{approval.decision}} dead page {{page.provider}}:{{page.entity_type}}:{{page.address}}",
    );

    Ok(DecideApprovalOutcome {
        entity_type: page_key.entity_type(),
        entity_ids,
    })
}

/// Reads the key of the page a `dead_page` approval request is about.
///
/// # Errors
///
/// Returns a not-found error for an unknown request, a precondition-failed error for a request
/// of another kind, a corrupt-data error for an unreadable stored kind or page key or a missing
/// review, and a database error when the query fails.
async fn read_reviewed_page_key(
    tx: &mut Transaction<'_, Postgres>,
    approval_request_id: i64,
) -> Result<PageKey, Error> {
    let approval_request = sqlx::query!(
        r#"SELECT request.kind AS "kind: ApprovalKind",
                  review.provider AS "provider?",
                  review.entity_type AS "entity_type?",
                  review.address AS "address?"
           FROM approval_request request
           LEFT JOIN dead_page_review review ON review.approval_request_id = request.id
           WHERE request.id = $1"#,
        approval_request_id,
    )
    .fetch_optional(&mut **tx)
    .await
    .map_err(|err| {
        Error::from_typed_query(
            err,
            format_args!("kind of approval request {approval_request_id}"),
        )
    })?
    .ok_or_else(|| {
        Error::new(ErrorKind::NotFound(Some(format!(
            "approval request {approval_request_id} does not exist"
        ))))
    })?;

    if approval_request.kind != ApprovalKind::DeadPage {
        return Err(Error::new(ErrorKind::PreconditionFailed(format!(
            "approval request {approval_request_id} is a {}; only a {} can be decided",
            approval_request.kind,
            ApprovalKind::DeadPage,
        ))));
    }
    let (Some(provider), Some(entity_type), Some(address)) = (
        approval_request.provider,
        approval_request.entity_type,
        approval_request.address,
    ) else {
        return Err(Error::new(ErrorKind::CorruptData {
            message: format!(
                "dead_page approval request {approval_request_id} has no dead_page_review row naming its page"
            ),
            source: None,
        }));
    };
    parse_page_key(&provider, &entity_type, &address).map_err(|err| {
        Error::corrupt_data_with_source(
            format!(
                "page {provider}:{entity_type}:{address} of approval request \
                 {approval_request_id} is not a valid page key"
            ),
            err,
        )
    })
}

/// Closes an open approval request with the reviewer's decision.
///
/// The update matches only an open request, so of two decisions made at once one is refused.
///
/// # Errors
///
/// Returns a precondition-failed error naming the earlier decision when the request is not
/// open, and a database error when a query fails.
async fn record_decision(
    tx: &mut Transaction<'_, Postgres>,
    input: &DecideApprovalInput,
) -> Result<(), Error> {
    let closed_request = sqlx::query!(
        "UPDATE approval_request
         SET status = $2, decided_by = $3, decided_at = now(), decision_message = $4
         WHERE id = $1 AND status = 'open'",
        input.approval_request_id,
        input.decision.as_str(),
        input.decided_by,
        input.decision_message,
    )
    .execute(&mut **tx)
    .await?;

    if closed_request.rows_affected() == 0 {
        let earlier_decision = sqlx::query!(
            "SELECT status, decided_by FROM approval_request WHERE id = $1",
            input.approval_request_id,
        )
        .fetch_one(&mut **tx)
        .await?;
        return Err(Error::new(ErrorKind::PreconditionFailed(format!(
            "approval request {} cannot be {}; it was already {} by {}",
            input.approval_request_id,
            input.decision.as_str(),
            earlier_decision.status,
            earlier_decision.decided_by.as_deref().unwrap_or("unknown"),
        ))));
    }
    Ok(())
}

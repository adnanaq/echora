//! Temporal workflow definitions for `RefreshEpisodeWorkflow` and `RefreshCharacterWorkflow`.

#[expect(
    missing_docs,
    reason = "temporalio_macros generates undocumented associated constants"
)]
mod definitions {
    use echora_domain::EntityType;
    use temporalio_common::data_converters::RawValue;
    use temporalio_macros::{workflow, workflow_methods};
    use temporalio_sdk::{
        SyncWorkflowContext, WorkflowContext, WorkflowContextView, WorkflowResult,
    };

    use crate::refresh_types::{FetchRequestedUpdate, RefreshEntityInput, RefreshEntityOutcome};
    use crate::refresh_workflow::{
        EntityRefreshWorkflowState, RefreshCoreState, run_entity_refresh, validate_fetch_request,
    };

    /// Durable workflow refreshing one episode (`refresh-episode-<episode_id>`).
    #[workflow]
    #[derive(Debug)]
    pub struct RefreshEpisodeWorkflow {
        core: RefreshCoreState,
    }

    impl EntityRefreshWorkflowState for RefreshEpisodeWorkflow {
        const ENTITY_TYPE: EntityType = EntityType::Episode;

        fn core_state(&self) -> &RefreshCoreState {
            &self.core
        }

        fn core_state_mut(&mut self) -> &mut RefreshCoreState {
            &mut self.core
        }
    }

    #[workflow_methods]
    impl RefreshEpisodeWorkflow {
        /// Stores raw start input for deferred decoding inside [`Self::run`].
        #[init]
        fn new(_ctx: &WorkflowContextView, raw_input: RawValue) -> Self {
            Self {
                core: RefreshCoreState::from_raw(raw_input),
            }
        }

        /// Rejects malformed or out-of-range `fetch_requested` updates before writing history.
        ///
        /// # Errors
        ///
        /// Returns an error if `request.priority` is outside `1..=5`.
        #[update_validator(fetch_requested)]
        pub fn validate_fetch_requested(
            &self,
            _ctx: &WorkflowContextView,
            request: &FetchRequestedUpdate,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            validate_fetch_request(request)
        }

        /// Requests specific providers to refresh with a custom `max_age` and priority.
        #[update]
        pub fn fetch_requested(
            &mut self,
            _ctx: &mut SyncWorkflowContext<Self>,
            request: FetchRequestedUpdate,
        ) {
            self.core.apply_fetch_requested(request);
        }

        /// Marks that the episode needs a merge even if no provider page changed.
        #[signal]
        pub fn merge_requested(&mut self, _ctx: &mut SyncWorkflowContext<Self>) {
            self.core.apply_merge_requested();
        }

        /// Runs the episode refresh lifecycle and records the outcome via `record_refresh`.
        ///
        /// Malformed start inputs fail cleanly once with a non-retryable `ApplicationFailure`
        /// so the workflow ID is freed immediately. Every runtime failure or cancellation path
        /// records `RefreshOutcome::Failed` before returning. Any `merge_requested` signal or
        /// `fetch_requested` update arriving during the final activity triggers another cycle
        /// before the workflow completes.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable workflow failure on invalid input, or a workflow failure or
        /// cancellation when `list_pages`, `merge_episode`, `record_page_failure`, or
        /// `record_refresh` fails, or when the workflow is cancelled.
        #[run]
        pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<RefreshEntityOutcome> {
            Ok(run_entity_refresh::<Self, RefreshEntityInput>(ctx)
                .await?
                .outcome)
        }
    }

    /// Durable workflow refreshing one character (`refresh-character-<character_id>`).
    #[workflow]
    #[derive(Debug)]
    pub struct RefreshCharacterWorkflow {
        core: RefreshCoreState,
    }

    impl EntityRefreshWorkflowState for RefreshCharacterWorkflow {
        const ENTITY_TYPE: EntityType = EntityType::Character;

        fn core_state(&self) -> &RefreshCoreState {
            &self.core
        }

        fn core_state_mut(&mut self) -> &mut RefreshCoreState {
            &mut self.core
        }
    }

    #[workflow_methods]
    impl RefreshCharacterWorkflow {
        /// Stores raw start input for deferred decoding inside [`Self::run`].
        #[init]
        fn new(_ctx: &WorkflowContextView, raw_input: RawValue) -> Self {
            Self {
                core: RefreshCoreState::from_raw(raw_input),
            }
        }

        /// Rejects malformed or out-of-range `fetch_requested` updates before writing history.
        ///
        /// # Errors
        ///
        /// Returns an error if `request.priority` is outside `1..=5`.
        #[update_validator(fetch_requested)]
        pub fn validate_fetch_requested(
            &self,
            _ctx: &WorkflowContextView,
            request: &FetchRequestedUpdate,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            validate_fetch_request(request)
        }

        /// Requests specific providers to refresh with a custom `max_age` and priority.
        #[update]
        pub fn fetch_requested(
            &mut self,
            _ctx: &mut SyncWorkflowContext<Self>,
            request: FetchRequestedUpdate,
        ) {
            self.core.apply_fetch_requested(request);
        }

        /// Marks that the character needs a merge even if no provider page changed.
        #[signal]
        pub fn merge_requested(&mut self, _ctx: &mut SyncWorkflowContext<Self>) {
            self.core.apply_merge_requested();
        }

        /// Runs the character refresh lifecycle and records the outcome via `record_refresh`.
        ///
        /// Malformed start inputs fail cleanly once with a non-retryable `ApplicationFailure`
        /// so the workflow ID is freed immediately. Every runtime failure or cancellation path
        /// records `RefreshOutcome::Failed` before returning. Any `merge_requested` signal or
        /// `fetch_requested` update arriving during the final activity triggers another cycle
        /// before the workflow completes.
        ///
        /// # Errors
        ///
        /// Returns a non-retryable workflow failure on invalid input, or a workflow failure or
        /// cancellation when `list_pages`, `merge_character`, `record_page_failure`, or
        /// `record_refresh` fails, or when the workflow is cancelled.
        #[run]
        pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<RefreshEntityOutcome> {
            Ok(run_entity_refresh::<Self, RefreshEntityInput>(ctx)
                .await?
                .outcome)
        }
    }
}

#[doc(inline)]
pub use definitions::{RefreshCharacterWorkflow, RefreshEpisodeWorkflow};

//! Temporal workflow definitions for `RefreshEpisodeWorkflow` and `RefreshCharacterWorkflow`.

#[allow(
    missing_docs,
    reason = "temporalio_macros generates undocumented associated constants"
)]
mod definitions {
    use echora_domain::EntityType;
    use temporalio_macros::{workflow, workflow_methods};
    use temporalio_sdk::{
        SyncWorkflowContext, WorkflowContext, WorkflowContextView, WorkflowResult,
    };

    use crate::refresh_anime_types::{
        FetchRequestedSignal, RefreshEntityInput, RefreshEntityOutcome,
    };
    use crate::refresh_anime_workflow::{
        EntityRefreshWorkflowState, RefreshCoreState, run_entity_refresh,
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
        /// Initializes `RefreshEpisodeWorkflow` from `input`.
        #[init]
        fn new(_ctx: &WorkflowContextView, input: RefreshEntityInput) -> Self {
            Self {
                core: RefreshCoreState::new(input),
            }
        }

        /// Requests specific providers to refresh with a custom `max_age` and priority.
        #[signal]
        pub fn fetch_requested(
            &mut self,
            _ctx: &mut SyncWorkflowContext<Self>,
            signal: FetchRequestedSignal,
        ) {
            self.core.apply_fetch_requested(signal);
        }

        /// Marks that the episode needs a merge even if no provider page changed.
        #[signal]
        pub fn merge_requested(&mut self, _ctx: &mut SyncWorkflowContext<Self>) {
            self.core.apply_merge_requested();
        }

        /// Runs the episode refresh lifecycle and records the outcome via `record_refresh`.
        ///
        /// Every failure or cancellation path records `RefreshOutcome::Failed` before returning.
        /// Any `merge_requested` or `fetch_requested` signal arriving during the final activity
        /// triggers another cycle before the workflow completes.
        ///
        /// # Errors
        ///
        /// Returns a workflow failure or cancellation when `list_pages`, `merge_episode`,
        /// `record_page_failure`, or `record_refresh` fails, or when the workflow is cancelled.
        #[run]
        pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<RefreshEntityOutcome> {
            Ok(run_entity_refresh(ctx).await?.outcome)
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
        /// Initializes `RefreshCharacterWorkflow` from `input`.
        #[init]
        fn new(_ctx: &WorkflowContextView, input: RefreshEntityInput) -> Self {
            Self {
                core: RefreshCoreState::new(input),
            }
        }

        /// Requests specific providers to refresh with a custom `max_age` and priority.
        #[signal]
        pub fn fetch_requested(
            &mut self,
            _ctx: &mut SyncWorkflowContext<Self>,
            signal: FetchRequestedSignal,
        ) {
            self.core.apply_fetch_requested(signal);
        }

        /// Marks that the character needs a merge even if no provider page changed.
        #[signal]
        pub fn merge_requested(&mut self, _ctx: &mut SyncWorkflowContext<Self>) {
            self.core.apply_merge_requested();
        }

        /// Runs the character refresh lifecycle and records the outcome via `record_refresh`.
        ///
        /// Every failure or cancellation path records `RefreshOutcome::Failed` before returning.
        /// Any `merge_requested` or `fetch_requested` signal arriving during the final activity
        /// triggers another cycle before the workflow completes.
        ///
        /// # Errors
        ///
        /// Returns a workflow failure or cancellation when `list_pages`, `merge_character`,
        /// `record_page_failure`, or `record_refresh` fails, or when the workflow is cancelled.
        #[run]
        pub async fn run(ctx: &mut WorkflowContext<Self>) -> WorkflowResult<RefreshEntityOutcome> {
            Ok(run_entity_refresh(ctx).await?.outcome)
        }
    }
}

#[doc(inline)]
pub use definitions::{RefreshCharacterWorkflow, RefreshEpisodeWorkflow};

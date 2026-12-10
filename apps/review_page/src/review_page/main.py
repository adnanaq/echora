"""Launch the review page web server with configured file storage and uvicorn settings.

Run this entry point from the repository root so default relative paths for the
seed-cleaning directory (``data/seed_cleaning``) resolve accurately. In the
development Docker stack, this module runs as the ``review-page`` container
service.
"""

import uvicorn
from common.config import get_settings
from review_page.agent_suggestions_client import GrpcAgentSuggestionsClient
from review_page.app import create_app
from review_page.enrichment_run_client import GrpcSeedCleaningRunClient
from review_page.file_review_case_source import FileReviewCaseSource


def main() -> None:
    """Load review page settings, initialize the file source, and start the server."""
    settings = get_settings()
    config = settings.review_page
    service = settings.service
    run_client = GrpcSeedCleaningRunClient(
        service.resolve_client_address(
            service.enrichment_service_host, service.enrichment_service_port
        )
    )
    suggestion_client = GrpcAgentSuggestionsClient(
        service.resolve_client_address(
            service.agent_service_host, service.agent_service_port
        )
    )
    try:
        source = FileReviewCaseSource(
            config.review_page_data_dir,
            seed_file=config.review_page_seed_file,
            run_client=run_client,
        )
        app = create_app(source, suggestion_client=suggestion_client)
        uvicorn.run(
            app,
            host=config.review_page_host,
            port=config.review_page_port,
        )
    finally:
        run_client.close_channel()
        suggestion_client.close_channel()


if __name__ == "__main__":
    main()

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


def _resolve_client_host(configured_host: str) -> str:
    """Resolve wildcard bind hosts to loopback for local gRPC clients.

    Args:
        configured_host: Host configured for a gRPC service.

    Returns:
        ``127.0.0.1`` when ``configured_host`` is ``0.0.0.0``, else unchanged.
    """
    return "127.0.0.1" if configured_host == "0.0.0.0" else configured_host  # noqa: S104


def main() -> None:
    """Load review page settings, initialize the file source, and start the server."""
    settings = get_settings()
    config = settings.review_page
    service = settings.service
    enrichment_host = _resolve_client_host(service.enrichment_service_host)
    run_client = GrpcSeedCleaningRunClient(
        f"{enrichment_host}:{service.enrichment_service_port}"
    )
    agent_host = _resolve_client_host(service.agent_service_host)
    suggestion_client = GrpcAgentSuggestionsClient(
        f"{agent_host}:{service.agent_service_port}"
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

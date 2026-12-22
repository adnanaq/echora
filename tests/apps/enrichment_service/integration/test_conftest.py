from __future__ import annotations

import uuid

import pytest

from tests.apps.enrichment_service.integration.conftest import CatalogueService

pytestmark = pytest.mark.integration


def test_find_graph_edge_problems_orphan_and_one_way_edges_reported(
    catalogue_service: CatalogueService,
) -> None:
    first_work, second_work, missing_work = (str(uuid.uuid4()) for _ in range(3))
    ids = {"first": first_work, "second": second_work, "missing": missing_work}
    catalogue_service.run_sql(
        "INSERT INTO anime (id) VALUES (:'first'), (:'second');\n"
        "INSERT INTO graph_edge VALUES "
        "(:'first', 'anime', :'second', 'anime', 'SEQUEL'), "
        "(:'missing', 'anime', :'first', 'anime', 'SEQUEL');",
        ids,
    )
    assert catalogue_service.find_graph_edge_problems() == [
        "edges without a live node: 1",
        "work edges without their reverse: 2",
    ]

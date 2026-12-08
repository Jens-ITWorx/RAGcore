"""M10-05: an unauthenticated browser navigation lands on the sign-in page.

A person whose session expired must reach /login, not a raw JSON problem
document. API clients and form posts keep the stable 401 problem details.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ragcore.main import create_app

BROWSER = {"Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"}


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(), raise_server_exceptions=False)


@pytest.mark.parametrize(
    "path", ["/admin/dashboard", "/admin/answers", "/admin/sources", "/admin/query-lab"]
)
def test_browser_navigation_without_session_redirects_to_sign_in(
    client: TestClient, path: str
) -> None:
    response = client.get(path, headers=BROWSER, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_api_style_request_keeps_the_stable_problem(client: TestClient) -> None:
    response = client.get("/admin/dashboard", headers={"Accept": "application/json"})
    assert response.status_code == 401
    assert response.headers["content-type"].startswith("application/problem+json")


def test_form_post_without_session_is_not_redirected(client: TestClient) -> None:
    response = client.post(
        "/admin/answers", headers=BROWSER, data={"question": "x"}, follow_redirects=False
    )
    assert response.status_code == 401


def test_versioned_api_is_never_redirected(client: TestClient) -> None:
    response = client.post(
        "/v1/search", headers=BROWSER, json={"query": "x"}, follow_redirects=False
    )
    assert response.status_code == 401

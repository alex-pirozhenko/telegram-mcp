"""The plain HTTP routes the cluster deployment depends on.

These are asserted against the real Starlette app that FastMCP builds for the
streamable-HTTP transport, not against the handler functions directly — the
failure mode being guarded against is a route that exists as a function but
never makes it into the served app, which is exactly what a direct-call test
would miss.
"""

import telegram_mcp.http_routes as http_routes
from starlette.testclient import TestClient

from telegram_mcp.runtime import mcp


# Built once: FastMCP's StreamableHTTPSessionManager refuses to start twice per
# instance, so a per-test app would fail on the second lifespan. The client is
# used outside a `with` block on purpose — that skips the lifespan entirely,
# which these routes do not need and which keeps them honest about it.
_APP = mcp.streamable_http_app()


def _client() -> TestClient:
    return TestClient(_APP)


def test_health_returns_ok_without_telegram_connectivity():
    # No Telegram client is connected in tests, which is the point: the probe
    # must not depend on Telegram being reachable or k8s restarts the pod in a
    # loop during an outage it cannot fix.
    response = _client().get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_protected_resource_metadata_uses_configured_urls(monkeypatch):
    monkeypatch.setenv("TELEGRAM_MCP_RESOURCE_URL", "https://tg.example.com")
    monkeypatch.setenv("TELEGRAM_MCP_AUTH_SERVER_URL", "https://auth.example.com")

    response = _client().get("/.well-known/oauth-protected-resource")

    assert response.status_code == 200
    assert response.json() == {
        "resource": "https://tg.example.com",
        "authorization_servers": ["https://auth.example.com"],
    }


def test_protected_resource_metadata_defaults_to_homelab_urls(monkeypatch):
    monkeypatch.delenv("TELEGRAM_MCP_RESOURCE_URL", raising=False)
    monkeypatch.delenv("TELEGRAM_MCP_AUTH_SERVER_URL", raising=False)

    response = _client().get("/.well-known/oauth-protected-resource")

    assert response.json() == {
        "resource": "https://telegram-mcp.pirozhenko.me",
        "authorization_servers": ["https://auth.pirozhenko.me"],
    }


def test_mcp_unauthorized_challenges_with_resource_metadata(monkeypatch):
    monkeypatch.setenv("TELEGRAM_MCP_RESOURCE_URL", "https://tg.example.com")

    response = _client().get("/mcp-unauthorized")

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == (
        'Bearer resource_metadata="https://tg.example.com'
        '/.well-known/oauth-protected-resource"'
    )


def test_mcp_unauthorized_accepts_post():
    # Traefik's errors middleware replays the original request method when it
    # fetches the error page, and every MCP call is a POST.
    response = _client().post("/mcp-unauthorized")

    assert response.status_code == 401


def test_bearer_challenge_does_not_double_slash(monkeypatch):
    monkeypatch.setenv("TELEGRAM_MCP_RESOURCE_URL", "https://tg.example.com/")

    assert http_routes.bearer_challenge() == (
        'Bearer resource_metadata="https://tg.example.com'
        '/.well-known/oauth-protected-resource"'
    )

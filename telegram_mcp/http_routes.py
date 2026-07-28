"""Plain HTTP routes needed when the server runs behind the homelab Traefik edge.

Upstream only ever runs over stdio or bound to localhost, so it serves no plain
HTTP routes at all. Three are load-bearing in the cluster:

* ``/health`` — the ``McpServer`` Pulumi component hardwires the Kubernetes
  liveness and readiness probes to this path. Without it both probes 404
  forever and the pod crash-loops. Deliberately independent of Telegram
  connectivity: it reports that the HTTP server is up, nothing more. A probe
  that failed whenever Telegram was unreachable would restart the pod in a
  loop without ever fixing the upstream outage.

* ``/.well-known/oauth-protected-resource`` — RFC 9728 metadata so an MCP
  client can discover the authorization server. Token verification happens
  entirely at the Traefik JWT middleware; this only serves the static
  document. The IngressRoute exposes ``PathPrefix(`/.well-known/`)``
  unauthenticated for exactly this reason.

* ``/mcp-unauthorized`` — the Traefik ``errors`` middleware rewrites both 401
  (no/invalid JWT) and 403 (valid JWT, wrong ``aud``) to this path, so it has
  to answer with the ``WWW-Authenticate`` challenge pointing back at the
  metadata document above.
"""

from __future__ import annotations

import os

from starlette.requests import Request
from starlette.responses import JSONResponse

from telegram_mcp.runtime import mcp

DEFAULT_RESOURCE_URL = "https://telegram-mcp.pirozhenko.me"
DEFAULT_AUTH_SERVER_URL = "https://auth.pirozhenko.me"

PROTECTED_RESOURCE_PATH = "/.well-known/oauth-protected-resource"


def resource_url() -> str:
    return os.getenv("TELEGRAM_MCP_RESOURCE_URL", DEFAULT_RESOURCE_URL)


def auth_server_url() -> str:
    return os.getenv("TELEGRAM_MCP_AUTH_SERVER_URL", DEFAULT_AUTH_SERVER_URL)


def protected_resource_document() -> dict:
    """The RFC 9728 document served at ``/.well-known/oauth-protected-resource``."""
    return {
        "resource": resource_url(),
        "authorization_servers": [auth_server_url()],
    }


def bearer_challenge() -> str:
    """The ``WWW-Authenticate`` value that starts RFC 9728 discovery."""
    metadata_url = f"{resource_url().rstrip('/')}{PROTECTED_RESOURCE_PATH}"
    return f'Bearer resource_metadata="{metadata_url}"'


@mcp.custom_route("/health", methods=["GET"])
async def health_check(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


@mcp.custom_route(PROTECTED_RESOURCE_PATH, methods=["GET"])
async def protected_resource_metadata(request: Request) -> JSONResponse:
    return JSONResponse(protected_resource_document())


@mcp.custom_route("/mcp-unauthorized", methods=["GET", "POST"])
async def mcp_unauthorized(request: Request) -> JSONResponse:
    return JSONResponse(
        {"error": "unauthorized"},
        status_code=401,
        headers={"WWW-Authenticate": bearer_challenge()},
    )

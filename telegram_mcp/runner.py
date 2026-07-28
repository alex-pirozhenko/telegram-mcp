"""Application entrypoints for the Telegram MCP server."""

from telegram_mcp.install_guard import UnsafeInstallationError, assert_safe_distribution

try:
    assert_safe_distribution()
except UnsafeInstallationError as exc:
    raise SystemExit(str(exc)) from None

from telethon.errors import AuthKeyDuplicatedError

from telegram_mcp import runtime as _runtime
from telegram_mcp.runtime import *
import telegram_mcp.tools  # noqa: F401 - registers MCP tools via decorators
import telegram_mcp.http_routes  # noqa: F401 - registers /health and OAuth routes

# Strong references to fire-and-forget tasks. asyncio only holds weak ones, so
# without this the background connect task can be garbage collected mid-flight.
_BACKGROUND_TASKS: set = set()


async def _connect_authorized_client(label, client) -> None:
    # Tolerate a transient AuthKeyDuplicatedError (the same session briefly seen
    # from two IPs, e.g. during a VPN reconnect) with a bounded retry so a blip
    # does not take the whole server down. Give each concurrent client its own
    # session (TELEGRAM_SESSION_STRINGS pool or TELEGRAM_SESSION_STRING_<LABEL>)
    # to avoid the collision entirely.
    max_attempts = 4
    for attempt in range(1, max_attempts + 1):
        try:
            await client.connect()
            break
        except AuthKeyDuplicatedError:
            if attempt >= max_attempts:
                raise
            delay = min(2**attempt, 15)
            print(
                f"AuthKeyDuplicatedError connecting '{label}' (attempt "
                f"{attempt}/{max_attempts}): session in use from another IP. "
                f"Retrying in {delay}s. If this persists, give each concurrent "
                "client its own session via TELEGRAM_SESSION_STRINGS or "
                "TELEGRAM_SESSION_STRING_<LABEL>.",
                file=sys.stderr,
            )
            try:
                await client.disconnect()
            except Exception:
                pass
            await asyncio.sleep(delay)

    if await client.is_user_authorized():
        return

    raise RuntimeError(
        f"Telegram client '{label}' is not authorized. Interactive phone login "
        "is disabled for the MCP server because it runs over stdio. Generate a "
        "session string with `uv run session_string_generator.py`, then set "
        "TELEGRAM_SESSION_STRING or TELEGRAM_SESSION_STRING_<LABEL> in .env. "
        "For existing file sessions, run the login outside the MCP server first."
    )


def _configure_transport_security() -> None:
    """Wire MCP_ALLOWED_HOSTS/MCP_ALLOWED_ORIGINS into FastMCP's DNS-rebinding
    protection, e.g. when the server sits behind a reverse proxy on a public
    domain instead of only being reached via 127.0.0.1/localhost.
    """
    raw_hosts = os.getenv("MCP_ALLOWED_HOSTS", "")
    allowed_hosts = [h.strip() for h in raw_hosts.split(",") if h.strip()]
    if not allowed_hosts:
        return

    from mcp.server.transport_security import TransportSecuritySettings

    raw_origins = os.getenv("MCP_ALLOWED_ORIGINS", "")
    allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

    mcp.settings.transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts,
        allowed_origins=allowed_origins,
    )


async def _serve(transport: str) -> None:
    """Run the MCP server on the selected transport.

    HTTP transports let one long-lived process hold a single shared Telegram
    connection while multiple local MCP clients connect over HTTP, instead of
    each client spawning its own Telethon session (which Telegram
    throttles/flags). "http" is streamable HTTP — the current MCP transport
    that Claude Code (`--transport http`) and Codex (`--url`) speak natively;
    "sse" is kept for clients that only support the legacy SSE transport.
    """
    if transport in ("http", "sse"):
        mcp.settings.host = os.getenv("MCP_HOST", "127.0.0.1")
        mcp.settings.port = int(os.getenv("MCP_PORT", "8765"))
        _configure_transport_security()
        if transport == "http":
            await mcp.run_streamable_http_async()
        else:
            await mcp.run_sse_async()
    else:
        # Use the asynchronous entrypoint instead of mcp.run()
        await mcp.run_stdio_async()


async def _connect_and_warm(labels: str) -> None:
    """Connect every client, then warm its entity cache."""
    await asyncio.gather(*(_connect_authorized_client(label, cl) for label, cl in clients.items()))
    print(f"Telegram client(s) connected ({labels}).", file=sys.stderr)

    # Warm entity caches — StringSession has no persistent cache, so fetch all
    # dialogs once per client to populate them. A failure here is not fatal:
    # resolve_entity() re-warms the cache on miss anyway.
    try:
        await asyncio.gather(*(cl.get_dialogs() for cl in clients.values()))
        print("Entity caches warmed.", file=sys.stderr)
    except Exception as warm_exc:
        print(f"Entity cache warm failed: {warm_exc}", file=sys.stderr)


async def _connect_with_retry(labels: str) -> None:
    """Reach Telegram in the background, retrying indefinitely.

    Deliberately never gives up. Under Kubernetes the overwhelmingly likely
    reason the first attempt fails is that the CiliumNetworkPolicy granting
    egress has not been applied yet — and that resolves by itself moments
    later. Exiting instead would crash-loop the pod, and because the readiness
    probe gates the rollout, the rollout would never complete, so the very
    NetworkPolicy being waited on would never be created. That deadlock is not
    hypothetical: it blocked the first deploy of this server.
    """
    delay = 5
    while True:
        try:
            await _connect_and_warm(labels)
            return
        except Exception as exc:
            print(
                f"Telegram connection failed ({exc}); retrying in {delay}s.",
                file=sys.stderr,
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)


async def _main() -> None:
    try:
        labels = ", ".join(clients.keys())
        print(f"Starting {len(clients)} Telegram client(s) ({labels})...", file=sys.stderr)

        transport = os.getenv("MCP_TRANSPORT", "stdio").lower()

        if transport in ("http", "sse"):
            # Start serving BEFORE Telegram is reachable. The HTTP transports
            # are the ones fronted by Kubernetes probes, and /health has to
            # answer from the moment the container starts or the pod is killed
            # for a dependency outage it cannot do anything about. Tools return
            # errors until the connection lands; that is strictly better than
            # a restart loop.
            _BACKGROUND_TASKS.add(asyncio.create_task(_connect_with_retry(labels)))
            print(
                f"Running MCP server ({transport}); Telegram connecting in background...",
                file=sys.stderr,
            )
            await _serve(transport)
        else:
            # stdio is one process per client with no health check in front of
            # it, so connecting first keeps upstream's behaviour: fail fast and
            # let the MCP client see the error.
            await _connect_and_warm(labels)
            print(f"Running MCP server ({transport})...", file=sys.stderr)
            await _serve(transport)
    except Exception as e:
        print(f"Error starting client: {e}", file=sys.stderr)
        if isinstance(e, sqlite3.OperationalError) and "database is locked" in str(e):
            print(
                "Database lock detected. Please ensure no other instances are running.",
                file=sys.stderr,
            )
        sys.exit(1)
    finally:
        try:
            await asyncio.gather(
                *(cl.disconnect() for cl in clients.values()), return_exceptions=True
            )
        except Exception:
            pass


def main() -> None:
    _configure_allowed_roots_from_cli(sys.argv[1:])
    _runtime._apply_exposed_tools_mode()
    asyncio.run(_main())


if __name__ == "__main__":
    main()

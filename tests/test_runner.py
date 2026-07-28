import asyncio

import pytest

from telegram_mcp import runner


class _FakeClient:
    def __init__(self, *, authorized: bool):
        self.authorized = authorized
        self.connected = False
        self.started = False

    async def connect(self):
        self.connected = True

    async def is_user_authorized(self):
        return self.authorized

    async def start(self):
        self.started = True


@pytest.mark.asyncio
async def test_connect_authorized_client_uses_existing_session_without_interactive_start():
    client = _FakeClient(authorized=True)

    await runner._connect_authorized_client("default", client)

    assert client.connected is True
    assert client.started is False


@pytest.mark.asyncio
async def test_connect_authorized_client_rejects_unauthorized_session():
    client = _FakeClient(authorized=False)

    with pytest.raises(RuntimeError, match="Interactive phone login is disabled"):
        await runner._connect_authorized_client("default", client)

    assert client.connected is True
    assert client.started is False


class _FakeSettings:
    def __init__(self):
        self.host = None
        self.port = None
        self.transport_security = None


class _FakeMcp:
    def __init__(self):
        self.settings = _FakeSettings()
        self.ran = None

    async def run_stdio_async(self):
        self.ran = "stdio"

    async def run_sse_async(self):
        self.ran = "sse"

    async def run_streamable_http_async(self):
        self.ran = "http"


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["stdio", "unknown"])
async def test_serve_defaults_to_stdio(monkeypatch, transport):
    fake = _FakeMcp()
    monkeypatch.setattr(runner, "mcp", fake)

    await runner._serve(transport)

    assert fake.ran == "stdio"


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "sse"])
async def test_serve_http_transports_bind_host_and_port(monkeypatch, transport):
    fake = _FakeMcp()
    monkeypatch.setattr(runner, "mcp", fake)
    monkeypatch.setenv("MCP_HOST", "0.0.0.0")
    monkeypatch.setenv("MCP_PORT", "9000")

    await runner._serve(transport)

    assert fake.ran == transport
    assert fake.settings.host == "0.0.0.0"
    assert fake.settings.port == 9000


@pytest.mark.asyncio
async def test_serve_http_uses_default_host_and_port(monkeypatch):
    fake = _FakeMcp()
    monkeypatch.setattr(runner, "mcp", fake)
    monkeypatch.delenv("MCP_HOST", raising=False)
    monkeypatch.delenv("MCP_PORT", raising=False)

    await runner._serve("http")

    assert fake.ran == "http"
    assert fake.settings.host == "127.0.0.1"
    assert fake.settings.port == 8765


@pytest.mark.asyncio
async def test_serve_http_leaves_transport_security_unset_by_default(monkeypatch):
    fake = _FakeMcp()
    monkeypatch.setattr(runner, "mcp", fake)
    monkeypatch.delenv("MCP_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("MCP_ALLOWED_ORIGINS", raising=False)

    await runner._serve("http")

    assert fake.settings.transport_security is None


@pytest.mark.asyncio
async def test_serve_http_configures_allowed_hosts(monkeypatch):
    fake = _FakeMcp()
    monkeypatch.setattr(runner, "mcp", fake)
    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "mcp.example.com, localhost:8765")
    monkeypatch.setenv("MCP_ALLOWED_ORIGINS", "https://mcp.example.com")

    await runner._serve("http")

    security = fake.settings.transport_security
    assert security.enable_dns_rebinding_protection is True
    assert security.allowed_hosts == ["mcp.example.com", "localhost:8765"]
    assert security.allowed_origins == ["https://mcp.example.com"]


@pytest.mark.asyncio
async def test_http_transport_serves_before_telegram_connects(monkeypatch):
    """The HTTP server must not wait on Telegram.

    Regression test for a deploy deadlock: /health is what the Kubernetes
    readiness probe hits, and the rollout gates on it. When startup blocked on
    reaching Telegram, the pod never became ready, so Pulumi never created the
    CiliumNetworkPolicy granting Telegram egress — which was the very thing the
    connection was waiting for.
    """
    monkeypatch.setenv("MCP_TRANSPORT", "http")
    monkeypatch.setattr(runner, "clients", {})

    connect_started = asyncio.Event()
    served = asyncio.Event()

    async def _never_connects(labels):
        connect_started.set()
        await asyncio.Event().wait()  # hangs forever, like an unreachable Telegram

    async def _fake_serve(transport):
        served.set()

    monkeypatch.setattr(runner, "_connect_and_warm", _never_connects)
    monkeypatch.setattr(runner, "_serve", _fake_serve)

    await asyncio.wait_for(runner._main(), timeout=5)

    assert served.is_set(), "HTTP server must start even when Telegram is unreachable"


@pytest.mark.asyncio
async def test_stdio_transport_still_connects_before_serving(monkeypatch):
    """stdio keeps upstream's fail-fast ordering — no probe sits in front of it."""
    monkeypatch.setenv("MCP_TRANSPORT", "stdio")
    monkeypatch.setattr(runner, "clients", {})

    order = []

    async def _connect(labels):
        order.append("connect")

    async def _fake_serve(transport):
        order.append("serve")

    monkeypatch.setattr(runner, "_connect_and_warm", _connect)
    monkeypatch.setattr(runner, "_serve", _fake_serve)

    await asyncio.wait_for(runner._main(), timeout=5)

    assert order == ["connect", "serve"]


@pytest.mark.asyncio
async def test_connect_with_retry_survives_a_failing_attempt(monkeypatch):
    """A failed connect must retry, not exit — the netpol usually lands moments later."""
    attempts = []

    async def _flaky(labels):
        attempts.append(labels)
        if len(attempts) < 3:
            raise OSError("network is unreachable")

    monkeypatch.setattr(runner, "_connect_and_warm", _flaky)
    # Capture the real sleep first: runner.asyncio IS the asyncio module, so
    # a lambda referring to asyncio.sleep would call the patched version.
    real_sleep = asyncio.sleep
    monkeypatch.setattr(runner.asyncio, "sleep", lambda _d: real_sleep(0))

    await asyncio.wait_for(runner._connect_with_retry("default"), timeout=5)

    assert len(attempts) == 3

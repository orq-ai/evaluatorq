"""Canonical Orq SDK client construction — do not build ``Orq(...)`` elsewhere.

Five call sites each carried their own copy of the same four steps: lazy-import
the optional SDK, translate ``ModuleNotFoundError`` into an install hint, read
``ORQ_API_KEY``, and apply the ``ORQ_BASE_URL`` default. Two of the five had
drifted and never passed ``server_url`` at all, so a self-hosted deployment was
silently ignored on those paths.

Callers that need a domain-specific exception (e.g. red team's
``CredentialError``) should check the key themselves and pass it in — this
module raises ``ValueError`` for a missing key and ``ImportError`` for a missing
SDK, nothing else.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import quote

import httpx
from loguru import logger

from evaluatorq.common.env_config import DEFAULT_ORQ_BASE_URL, env_raw

if TYPE_CHECKING:
    from orq_ai_sdk import Orq

_INSTALL_HINT = (
    'The orq_ai_sdk package is not installed. Install it with: '
    'uv add "evaluatorq[orq]" (or: python -m pip install "evaluatorq[orq]")'
)


def orq_server_url() -> str:
    """Return the Orq API base URL, honouring ``ORQ_BASE_URL``."""
    return env_raw('ORQ_BASE_URL', DEFAULT_ORQ_BASE_URL)


def resolve_orq_client(api_key: str | None = None, base_url: str | None = None) -> Orq:
    """Build an Orq SDK client from ``api_key`` or ``ORQ_API_KEY``.

    ``base_url`` overrides ``ORQ_BASE_URL`` for one client, so a caller holding a
    self-hosted host in a variable does not have to set an environment variable
    to reach it.

    Raises:
        ImportError: the optional ``orq-ai-sdk`` dependency is not installed.
        ValueError: no API key was passed and ``ORQ_API_KEY`` is unset.
    """
    key = api_key or env_raw('ORQ_API_KEY')
    if not key:
        raise ValueError('ORQ_API_KEY environment variable must be set to reach the Orq API.')

    try:
        from orq_ai_sdk import Orq
    except ModuleNotFoundError as e:  # pragma: no cover - extra not installed
        raise ImportError(_INSTALL_HINT) from e

    return Orq(api_key=key, server_url=base_url or orq_server_url())


def agent_workspace_id(client: Orq, agent_key: str) -> str | None:
    """The workspace UUID of an Orq agent, or ``None`` with a warning when it cannot be read.

    The API still returns ``workspace_id`` on ``GET /v2/agents/{key}``, but the SDK's agent model dropped the
    field in orq-ai-sdk 4.12, so this reads the raw response with the client's own host, key and HTTP client.
    A client that authenticates through hooks (the CLI OAuth login) has no key here and gets ``None``.
    """
    config = getattr(client, 'sdk_configuration', None)
    security = getattr(config, 'security', None)
    if callable(security):
        security = security()
    api_key = getattr(security, 'api_key', None)
    http = getattr(config, 'client', None)
    if config is None or http is None or not isinstance(api_key, str) or not api_key:
        logger.warning(
            f'The workspace of agent {agent_key!r} is not recorded: the Orq client has no API key to read it with.'
        )
        return None
    try:
        base_url = config.get_server_details()[0].rstrip('/')
        response = http.get(
            f'{base_url}/v2/agents/{quote(agent_key, safe="")}',
            headers={'Authorization': f'Bearer {api_key}'},
            timeout=10.0,
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        logger.warning(f'The workspace of agent {agent_key!r} is not recorded: {exc}')
        return None
    value = payload.get('workspace_id') if isinstance(payload, dict) else None
    return value if isinstance(value, str) and value else None


async def close_orq_client(client: Orq) -> None:
    """Close both transports owned by an Orq SDK client, when they were created."""
    async_exit = getattr(client, '__aexit__', None)
    sync_exit = getattr(client, '__exit__', None)
    try:
        if async_exit is not None:
            await async_exit(None, None, None)
    finally:
        if sync_exit is not None:
            sync_exit(None, None, None)


async def delete_workspace_model(model_id: str, *, api_key: str, base_url: str, timeout: float) -> httpx.Response:
    """Send the encoded model ID through the Orq transport, which follows the API's redirect."""
    client = resolve_orq_client(api_key=api_key, base_url=base_url)
    try:
        config = client.sdk_configuration
        http = config.async_client
        if http is None:
            raise httpx.RequestError('Orq client has no async transport.')
        server_url = config.get_server_details()[0].rstrip('/')
        request = http.build_request(
            method='DELETE',
            url=f'{server_url}/v2/workspace-models/{quote(model_id, safe="")}',
            headers={'Authorization': f'Bearer {api_key}'},
            timeout=timeout,
        )
        return await http.send(request)
    finally:
        await close_orq_client(client)


class OrqProfile(NamedTuple):
    """One credentials profile from the ``orq`` CLI."""

    name: str
    api_key: str
    server: str | None
    active: bool


def _stored_profile_keys(path: Path) -> dict[str, str]:
    """Read CLI-managed API keys from its private local credential file."""
    try:
        if os.name != 'nt' and stat.S_IMODE(path.stat().st_mode) & 0o077:
            logger.warning('Orq profile credentials at {} are not private; run orq doctor --fix', path)
            return {}
        stored = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        logger.warning('Could not read Orq profile credentials at {}: {}', path, exc)
        return {}
    rows = stored.get('profiles') if isinstance(stored, dict) else None
    if not isinstance(rows, dict):
        return {}
    return {
        name: key
        for name, entry in rows.items()
        if isinstance(name, str)
        and isinstance(entry, dict)
        and isinstance(key := entry.get('api_key'), str)
        and key
        and '*' not in key
    }


def list_orq_profiles(timeout: float = 5.0) -> tuple[OrqProfile, ...]:
    """Profiles the installed ``orq`` CLI knows, or none when it is missing, fails, or has no keys.

    The CLI masks keys in its JSON output, so masked entries are resolved from
    its private local credential file. Profiles without an API key are skipped.
    """
    binary = shutil.which('orq')
    if binary is None:
        return ()
    environment = os.environ.copy()
    environment.pop('ORQ_VERBOSE', None)
    environment.pop('ORQ_JMESPATH', None)
    try:
        result = subprocess.run(
            [binary, 'auth', 'profile', 'list', '-o', 'json', '--no-input'],
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        listing = json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        logger.warning('Could not read profiles from the installed orq CLI: {}', exc)
        return ()
    rows = listing.get('profiles') if isinstance(listing, dict) else listing
    if not isinstance(rows, list):
        logger.warning(
            'Could not read profiles from the installed orq CLI (exit {}): {}',
            result.returncode,
            result.stderr.strip()[:200] or 'unexpected JSON response',
        )
        return ()
    stored_keys = _stored_profile_keys(Path.home() / '.orq' / 'credentials.json')
    profiles: list[OrqProfile] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name, api_key = row.get('name'), row.get('api_key')
        if isinstance(name, str) and name and isinstance(api_key, str) and api_key:
            resolved_key = stored_keys.get(name) if '*' in api_key else api_key
            if not resolved_key:
                logger.warning('Skipping Orq profile {} because its API key is unavailable', name)
                continue
            server = row.get('server')
            profiles.append(
                OrqProfile(
                    name, resolved_key, server if isinstance(server, str) and server else None, bool(row.get('active'))
                )
            )
    return tuple(profiles)

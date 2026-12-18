"""Switching catalogue models on and off for the dashboard's workspace (`/v2/workspace-models`).

A CLI OAuth sign-in names a person, so it may manage models when that person holds the workspace Admin role. An
API key names no one; it counts as an admin when Orq lets it list the workspace users.
"""

from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING, NamedTuple
from urllib.parse import quote

import httpx
from loguru import logger

from evaluatorq.common.cli_oauth import OrqCLIError, is_workspace_admin, set_workspace_model
from evaluatorq.common.orq_client import close_orq_client, resolve_orq_client

if TYPE_CHECKING:
    from evaluatorq.dashboard.auth import DashboardAuth

_TIMEOUT_MS = 15_000
# Whether to draw the switches. A sign-in's admin rights rarely change, so a yes is kept for half an hour; a no or a
# failed check expires sooner. Only the page reads this: the toggle route checks again, uncached, because a CLI
# sign-in can change person under the same key.
_ADMIN_YES_TTL_S = 30 * 60.0
_ADMIN_NO_TTL_S = 60.0
_admin_answers: dict[tuple[object, ...], tuple[float, AdminAnswer]] = {}


class WorkspaceModelError(RuntimeError):
    """Orq refused or could not be reached; the message is what the row shows."""


class AdminCheckError(RuntimeError):
    """The admin check could not answer yes or no; the message says why."""


class AdminAnswer(NamedTuple):
    """Whether a sign-in may switch models, and why the check could not tell when it could not."""

    allowed: bool
    problem: str | None = None


async def can_manage_models(auth: DashboardAuth) -> bool:
    """Whether *auth* may enable and disable workspace models; raises `AdminCheckError` when it cannot tell."""
    if auth.method == 'cli_oauth':
        try:
            return await is_workspace_admin(auth.base_url)
        except OrqCLIError as exc:
            raise AdminCheckError(str(exc)) from exc
    if not auth.api_key:
        return False
    # A key is no workspace member, so it has no role to read. Listing the members needs the user read permission,
    # which admin keys hold; a key with workspace-model write but no user read reads as no (ENG-3656).
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_MS / 1000) as http:
            response = await http.get(
                f'{auth.base_url.rstrip("/")}/v3/users',
                params={'limit': 1},
                headers={'Authorization': f'Bearer {auth.api_key}'},
            )
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise AdminCheckError(f'Orq could not be reached: {exc}') from exc
    if response.status_code in (401, 403):
        return False
    if not response.is_success:
        raise AdminCheckError(f'Orq answered HTTP {response.status_code} to the admin check')
    return True


async def may_manage_models(auth: DashboardAuth) -> AdminAnswer:
    """`can_manage_models` for drawing the switches, remembered per sign-in (a CLI check costs two `orq` runs, ~1 s).

    A check that cannot answer is logged and reads as no, with its reason, so it hides the switches with a note
    rather than failing the page.
    """
    secret = hashlib.sha256(auth.api_key.encode()).hexdigest() if auth.api_key else None
    key = (auth.method, auth.base_url, secret, auth.profile.name if auth.profile else None)
    hit = _admin_answers.get(key)
    if hit is not None and hit[0] > time.monotonic():
        return hit[1]
    try:
        answer = AdminAnswer(allowed=await can_manage_models(auth))
    except AdminCheckError as exc:
        logger.warning('The workspace admin check failed, so the model switches are hidden: {}', exc)
        answer = AdminAnswer(allowed=False, problem=str(exc))
    _admin_answers[key] = (time.monotonic() + (_ADMIN_YES_TTL_S if answer.allowed else _ADMIN_NO_TTL_S), answer)
    return answer


async def set_model_enabled(auth: DashboardAuth, model_id: str, *, enabled: bool) -> None:
    """Enable or disable *model_id* for the workspace; raises `WorkspaceModelError` with Orq's reason."""
    if auth.method == 'cli_oauth':
        try:
            await set_workspace_model(auth.base_url, model_id, enabled=enabled)
        except OrqCLIError as exc:
            raise WorkspaceModelError(str(exc)) from exc
        return
    if not enabled:
        await _disable(auth, model_id)
        return
    from orq_ai_sdk.models import NoResponseError, OrqError

    try:
        await _enable(auth, model_id)
    except OrqError as exc:
        raise WorkspaceModelError(f'HTTP {exc.status_code}: {exc.body[:300]}') from exc
    except (httpx.HTTPError, NoResponseError) as exc:
        raise WorkspaceModelError(f'Orq could not be reached: {exc}') from exc


async def _enable(auth: DashboardAuth, model_id: str) -> None:
    client = resolve_orq_client(api_key=auth.api_key, base_url=auth.base_url)
    try:
        await client.models.enable_async(model_id=model_id, timeout_ms=_TIMEOUT_MS)
    finally:
        await close_orq_client(client)


async def _disable(auth: DashboardAuth, model_id: str) -> None:
    if not auth.api_key:
        raise WorkspaceModelError('An Orq API key is required to disable workspace models.')
    if model_id in ('', '.', '..'):
        raise WorkspaceModelError('Unknown model ID.')
    # Published and generated SDKs disagree on escaping path parameters. Encode this segment at the HTTP boundary.
    model_segment = quote(model_id, safe='')
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_MS / 1000) as http:
            response = await http.delete(
                f'{auth.base_url.rstrip("/")}/v2/workspace-models/{model_segment}',
                headers={'Authorization': f'Bearer {auth.api_key}'},
            )
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise WorkspaceModelError(f'Orq could not be reached: {exc}') from exc
    if response.status_code != httpx.codes.NO_CONTENT:
        raise WorkspaceModelError(f'HTTP {response.status_code}: {response.text[:300]}')

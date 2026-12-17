"""The HTTP library the installed OpenAI SDK is built on, for tests that hand it a request, response, client or transport.

The lockfile installs openai 2.x on Python 3.10 and openai 3.x on 3.11 and later. openai 2.x is built on httpx and
openai 3.x on httpx2, and each version's signatures reject the other library's objects, so a test that builds with a
hard-coded ``httpx`` type-checks on one Python version only. Both versions bind their library to ``openai._httpx``,
so building through ``openai_httpx`` type-checks against whichever version is installed. The Anthropic SDK is built
on httpx2 on every Python version, so Anthropic tests import httpx2 directly.
"""

from __future__ import annotations

from openai import _httpx as openai_httpx

__all__ = ['openai_httpx']

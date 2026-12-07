"""Count tokens for the compression inspector with OpenAI's ``o200k_base`` encoding (GPT-4o and GPT-5).

The encoding's vocabulary is downloaded once on first use and cached by tiktoken. When it cannot be loaded, for
example offline on a first run, counts fall back to an estimate of ``CHARS_PER_ESTIMATED_TOKEN`` characters per token
and say so, rather than failing the page.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, lru_cache
from typing import TYPE_CHECKING

from loguru import logger

from evaluatorq.common.model_input import CHARS_PER_ESTIMATED_TOKEN

if TYPE_CHECKING:
    from tiktoken import Encoding

ENCODING_NAME = 'o200k_base'


@dataclass(frozen=True)
class TokenCounter:
    """Counts tokens in text; `estimated` is true when the tokenizer was unavailable and counts are a ratio."""

    estimated: bool

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self.estimated:
            # Rounded down, so pieces of a text never add up to more than the text itself.
            return len(text) // CHARS_PER_ESTIMATED_TOKEN
        return _count(text)


@cache
def _encoding() -> Encoding | None:
    try:
        import tiktoken

        return tiktoken.get_encoding(ENCODING_NAME)
    except (ImportError, OSError, ValueError) as exc:
        # A missing package, a failed vocabulary download (requests' errors are OSErrors) and a vocabulary that fails
        # its hash check all fall back to the estimate.
        logger.warning(
            'Token counts use an estimate of {} characters per token: the {} tokenizer could not be loaded ({}).',
            CHARS_PER_ESTIMATED_TOKEN,
            ENCODING_NAME,
            type(exc).__name__,
        )
        return None


@lru_cache(maxsize=1024)
def _count(text: str) -> int:
    encoding = _encoding()
    if encoding is None:
        return len(text) // CHARS_PER_ESTIMATED_TOKEN
    # Text that looks like a special token is counted as ordinary text, not rejected.
    return len(encoding.encode(text, disallowed_special=()))


def token_counter() -> TokenCounter:
    """The counter for this process: exact with the tokenizer, an estimate when it could not be loaded."""
    return TokenCounter(estimated=_encoding() is None)

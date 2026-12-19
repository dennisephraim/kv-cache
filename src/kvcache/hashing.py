"""Block hashing for prefix matching.

A prompt is cut into fixed-size blocks of tokens. Each block's key is a hash of
its own tokens *and* the key of the block before it, so a key identifies the
whole prefix up to and including that block, not just the block's own tokens.
This is the same scheme vLLM uses for automatic prefix caching.

Reuse isolation is implemented here and nowhere else: the first block is
chained to a root hash that depends on the scope. Two tenants with different
scopes get different keys for identical tokens, so neither can hit the other's
entries.
"""

from __future__ import annotations

import hashlib
from array import array
from typing import Optional, Sequence


def root_hash(scope: Optional[str]) -> bytes:
    """Starting point of a hash chain.

    ``scope=None`` is the shared (global) namespace. Any string is a private
    namespace. The two use different prefixes so no tenant name, including the
    empty string, can land in the global namespace.
    """
    if scope is None:
        return hashlib.sha256(b"kvcache/global").digest()
    return hashlib.sha256(b"kvcache/tenant\x00" + scope.encode("utf-8")).digest()


def block_hashes(
    tokens: Sequence[int], block_size: int, scope: Optional[str]
) -> list[bytes]:
    """Keys for every *full* block of ``tokens``.

    A trailing partial block gets no key and is therefore never cached.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    parent = root_hash(scope)
    keys: list[bytes] = []
    for start in range(0, len(tokens) - block_size + 1, block_size):
        chunk = array("q", tokens[start : start + block_size]).tobytes()
        parent = hashlib.sha256(parent + chunk).digest()
        keys.append(parent)
    return keys

"""Block hashing for prefix matching.

A prompt is cut into fixed-size blocks of tokens. Each block's key is a hash of
its own tokens *and* the key of the block before it, so a key identifies the
whole prefix up to and including that block, not just the block's own tokens.
This is the same scheme vLLM uses for automatic prefix caching.

Reuse isolation is implemented here and nowhere else. A chain starts from a
root that depends on the scope, so two tenants get different keys for
identical tokens and neither can hit the other's entries.

Public prefixes are the one exception. The server may register a prefix as
public (for example a common system prompt). Its blocks are hashed in the
shared namespace, and the tenant's identity is mixed in at the point where the
prompt leaves the public prefix. Everything after that point is private again.

    public prefix registered              nothing registered
    ------------------------              ------------------
    shared root                           tenant root
      -> public block 0                     -> private block 0
      -> public block 1                     -> private block 1
      -> + tenant identity                  -> ...
      -> private block 2
"""

from __future__ import annotations

import hashlib
from array import array
from functools import lru_cache
from typing import AbstractSet, Optional, Sequence

# Every hash input starts with a one-byte tag so that a root, a block and a
# tenant boundary can never produce the same input bytes.
_ROOT, _BLOCK, _BOUNDARY = b"R", b"B", b"T"

_sha = hashlib.sha256


@lru_cache(maxsize=None)
def root_hash(scope: Optional[str]) -> bytes:
    """Starting point of a hash chain.

    ``scope=None`` is the shared namespace. Any string is a private namespace.
    The two are built differently so no tenant name, including the empty
    string, can land in the shared namespace.
    """
    if scope is None:
        return _sha(_ROOT + b"shared").digest()
    return _sha(_ROOT + b"tenant\x00" + scope.encode("utf-8")).digest()


def chain_keys(
    tokens: Sequence[int],
    block_size: int,
    scope: Optional[str],
    public_keys: AbstractSet[bytes] = frozenset(),
) -> tuple[list[bytes], int]:
    """Keys for every *full* block of ``tokens``, and how many of them are shared.

    A trailing partial block gets no key and is therefore never cached.

    ``scope=None`` hashes the whole prompt in the shared namespace. Otherwise
    only leading blocks whose shared-namespace key is in ``public_keys`` are
    shared, and the rest is private to ``scope``.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    n_full = len(tokens) // block_size
    raw = array("q", tokens[: n_full * block_size]).tobytes()
    step = block_size * 8
    keys: list[bytes] = []
    i = 0

    parent = root_hash(None)
    if scope is None or public_keys:
        while i < n_full:
            key = _sha(_BLOCK + parent + raw[i * step : (i + 1) * step]).digest()
            if scope is not None and key not in public_keys:
                break
            keys.append(key)
            parent = key
            i += 1
    n_shared = i
    if scope is None:
        return keys, n_shared

    if n_shared == 0:
        parent = root_hash(scope)
    else:
        parent = _sha(_BOUNDARY + parent + scope.encode("utf-8")).digest()
    for j in range(i, n_full):
        parent = _sha(_BLOCK + parent + raw[j * step : (j + 1) * step]).digest()
        keys.append(parent)
    return keys, n_shared


def block_hashes(tokens: Sequence[int], block_size: int, scope: Optional[str]) -> list[bytes]:
    """Keys for every full block of ``tokens`` with no public prefixes registered."""
    return chain_keys(tokens, block_size, scope)[0]

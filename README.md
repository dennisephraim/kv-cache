# Tenant-Aware Prefix Caching for Multi-Tenant LLM Serving

A shared LLM server caches the key/value vectors of prompt prefixes so that
repeated prefixes are cheap. This project studies what happens when several
tenants share that cache:

* **Reuse isolation** – may tenant B reuse entries computed for tenant A?
* **Capacity isolation** – may tenant B's requests evict tenant A's entries?

## Policies compared

| Policy | Reuse | Capacity |
|---|---|---|
| `global` | shared by everyone | one pool, least recently used evicted first |
| `tenant_scoped` | per tenant | one pool, least recently used evicted first |
| `fixed_quota` | per tenant | hard cap per tenant; unused space stays empty |
| `borrowing` | per tenant | reserved share per tenant; idle space is lent and reclaimed |

## How the cache works

* A prompt is cut into fixed-size blocks of tokens. A block's key is a hash of
  its tokens chained with the previous block's key, so a key identifies the
  whole prefix up to that block (`src/kvcache/hashing.py`).
* Reuse isolation is done by seeding the hash chain with the tenant's identity.
  The tenant must be assigned by the server, never read from the request body.
* Capacity is counted in blocks. When a tenant needs a block, the policy
  decides whether it gets one and whose block is evicted
  (`src/kvcache/policies.py`).
* Blocks at the end of a prefix are always evicted before the blocks they
  depend on, so the cache never holds an unreachable block
  (`src/kvcache/cache.py`).

## Layout

```
src/kvcache/hashing.py    block keys and tenant scoping
src/kvcache/cache.py      the cache, eviction mechanics, per-tenant statistics
src/kvcache/policies.py   the four policies
tests/                    reuse-isolation and capacity-isolation tests
```

## Running the tests

```bash
python3 -m pytest -q
```

## Status

- [x] Cache core and four policies
- [x] Correctness tests
- [ ] Workload generator
- [ ] Trace-driven simulator
- [ ] Real-model server
- [ ] Experiments and report

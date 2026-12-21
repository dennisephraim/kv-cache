# Tenant-Aware Prefix Caching for Multi-Tenant LLM Serving

The project report is [report/report.pdf](report/report.pdf); its LaTeX source is `report/report.tex`.

A shared LLM server caches the key/value vectors of prompt prefixes so that
repeated prefixes are cheap. This project studies what happens when several
tenants share that cache:

* **Reuse isolation** – may tenant B reuse entries computed for tenant A?
* **Capacity isolation** – may tenant B's requests evict tenant A's entries?
* **Shared-prefix accounting** – when a prefix is safe to share, who pays for it?

## Policies compared

| Policy | Reuse | Capacity |
|---|---|---|
| `global` | shared by everyone | one pool, least recently used evicted first |
| `tenant_scoped` | per tenant | one pool, least recently used evicted first |
| `fixed_quota` | per tenant | hard cap per tenant; unused space stays empty |
| `borrowing` | per tenant | reserved share per tenant; idle space goes to whoever used it most recently |
| `proportional` | per tenant | weighted share per tenant; idle space is divided by weight |
| `fair_share` | per tenant | proportional, but a tenant's weight shrinks with its recent cache writes (Slurm-style decayed usage) |

## Charging rules for public prefixes

The server operator can register a prefix (for example a common system
prompt) as public. All tenants may then reuse it; everything after it stays
private. Three rules decide whose capacity it counts against:

| Rule | Who is charged |
|---|---|
| `first_inserter` | the tenant whose request created it; others reuse it for free and lose it when the payer evicts it |
| `split` | every tenant using it, in equal parts |
| `shared_pool` | nobody; it lives in capacity set aside for public prefixes |

## How the cache works

* A prompt is cut into fixed-size blocks of tokens. A block's key is a hash of
  its tokens chained with the previous block's key, so a key identifies the
  whole prefix up to that block (`src/kvcache/hashing.py`).
* Reuse isolation is done by seeding the hash chain with the tenant's identity.
  The tenant must be assigned by the server, never read from the request body.
* Capacity is counted in blocks. When a tenant needs a block, the policy
  decides whether it gets one and whose block is evicted
  (`src/kvcache/policies.py`).
* Blocks at the end of a prefix are evicted before the blocks they depend on
  (`src/kvcache/cache.py`).

## Layout

```
src/kvcache/hashing.py      block keys, tenant scoping, public prefixes
src/kvcache/cache.py        the cache, eviction mechanics, charging, statistics
src/kvcache/policies.py     the six policies
src/kvcache/workload.py     synthetic tenants: benign, noisy, mixed
src/kvcache/sim.py          trace-driven simulator and latency cost model
src/kvcache/experiments.py  named scenarios, multi-seed runs, summary tables
src/kvcache/sweeps.py       parameter sweeps over those scenarios
src/kvcache/plots.py        figures from sweep results
src/kvcache/engine.py       real-model engine: the cache holding real key/value tensors
src/kvcache/server.py       HTTP server; tenants are identified by API key
src/kvcache/realrun.py      the noisy-neighbour experiment on a real model
examples/keys.example.json  example tenant and operator keys for the server
tests/                      correctness tests
results/                    sweep results (CSV) and figures; see results/README.md
report/                     the project report: LaTeX source, figures and PDF
```

## Running

Tests:

```bash
python3 -m pytest -q
```

List the scenarios:

```bash
PYTHONPATH=src python3 -m kvcache.experiments --list
```

Run one over five seeds:

```bash
PYTHONPATH=src python3 -m kvcache.experiments noisy_neighbor --seeds 5
```

| Scenario | Question |
|---|---|
| `noisy_neighbor` | How much does a flooding tenant hurt a well-behaved one under each policy? |
| `three_tenants` | Who gets the space an idle tenant is not using? |
| `shared_prompt` | Who should pay for a system prompt most tenants use? |
| `diverse_tenant` | What does penalising cache writes cost a legitimate tenant? |
| `reuse_cost` | What does reuse isolation give up when tenants send identical prefixes? |

Rerun every sweep and redraw every figure (about four minutes on four cores;
figures need `pip install matplotlib`):

```bash
PYTHONPATH=src python3 -m kvcache.sweeps all --seeds 5 --out results
```

```bash
PYTHONPATH=src python3 -m kvcache.plots --results results
```

## Running a real model

The engine, server and real-model experiment need PyTorch and transformers:

```bash
pip install torch transformers
```

The same cache and policies are used, but each cached block now holds the
model's real key/value tensors, a hit skips real computation, and time is
measured with a clock.

Run the noisy-neighbour experiment on a real model, then compare it with the
simulator (results go to `results/real/`):

```bash
PYTHONPATH=src python3 -m kvcache.realrun --model HuggingFaceTB/SmolLM2-135M --seeds 2
```

Without internet access to the Hugging Face hub, build the same architecture
with random weights instead. Latency and memory depend on the architecture,
not the weight values, so the measurements are still valid; only the generated
text is noise:

```bash
PYTHONPATH=src python3 -m kvcache.realrun --random-model smollm2-135m --seeds 2
```

Start the HTTP server:

```bash
PYTHONPATH=src python3 -m kvcache.server --model HuggingFaceTB/SmolLM2-135M --keys examples/keys.example.json --policy borrowing
```

Send a request as one tenant:

```bash
curl -s localhost:8000/v1/completions -H "Authorization: Bearer sk-alice-change-me" -d '{"prompt": "You are a helpful assistant. What is a cache?", "max_tokens": 16}'
```

The tenant is taken from the API key and nothing else; a `tenant` field in the
request body is ignored. `usage.cached_tokens` in the reply says how much of
the prompt came from the cache. Send the same request twice to see it change.

Operator view of the cache (who holds what, who evicted whom):

```bash
curl -s localhost:8000/admin/stats -H "Authorization: Bearer sk-admin-change-me"
```

## Rebuilding the report

The report's figures are drawn from the files in `results/`, then the paper is
typeset with LaTeX (or upload the `report/` folder to Overleaf):

```bash
PYTHONPATH=src python3 -m kvcache.plots --paper
```

```bash
cd report && pdflatex report && pdflatex report
```

## Scope of the simulator's conclusions

The simulator does not run a model. It converts cache hits and misses into
latency with a fixed cost per token, and serves requests one at a time. Its
results describe allocation and eviction behaviour under that cost model, not
the absolute latency of any real serving engine.

## Status

- [x] Cache core and policies
- [x] Proportional share and Slurm-style fair share
- [x] Public-prefix sharing with three charging rules
- [x] Correctness tests
- [x] Workload generator
- [x] Trace-driven simulator
- [x] Parameter sweeps and plots
- [x] Real-model engine, HTTP server and real-model experiment
- [x] Report (`report/report.pdf`)

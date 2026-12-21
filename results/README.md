# Results

Two kinds of results are here.

**Simulator sweeps** (everything except `real/`). No model was run. Latency
comes from a fixed cost per token (0.1 ms for a computed token, 0.002 ms for a
cached one, 2 ms per request), and requests are served one at a time. The
findings describe how the policies allocate and evict under that cost model.

**Real-model measurement** (`real/`). The noisy-neighbour experiment run on an
actual model with real key/value tensors and a clock. See the last section.

Each sweep ran 5 seeds per value. Lines are means; bands are 95% confidence
intervals. In a legend, `a = b` means the two cases gave identical numbers and
`a ≈ b` means their lines are too close to tell apart at that scale.

## Regenerating

```bash
PYTHONPATH=src python3 -m kvcache.sweeps all --seeds 5 --out results
```

```bash
PYTHONPATH=src python3 -m kvcache.plots --results results
```

## Files

| Sweep (CSV) | Figure | What is varied |
|---|---|---|
| `cache_pressure.csv` | `figures/cache_pressure.png` | Cache size, noisy-neighbour scenario |
| `cache_pressure.csv` | `figures/latency_percentiles.png` | Nothing: median and tail latency at 1024 blocks |
| `noisy_rate.csv` | `figures/noisy_rate.png` | Noisy tenant's request rate |
| `prefix_length.csv` | `figures/prefix_length.png` | Prefix length, at constant cache pressure |
| `heavy_demand.csv` | `figures/heavy_demand.png` | How much cache the heavy tenant needs, three-tenant scenario |
| `half_life.csv` | `figures/half_life.png` | Half-life used by fair share |
| `prompt_length.csv` | `figures/prompt_length.png` | Length of the shared system prompt |
| `diverse_tenant.csv` | `figures/diverse_tenant.png` | How much of a legitimate tenant's workload is new |
| `reuse_cost.csv` | `figures/reuse_cost.png` | How often tenants send identical, unregistered prefixes |
| `real/rows.csv`, `real/meta.json` | `figures/real_vs_simulated.png` | Nothing: measured on a model, next to the simulator |

Each CSV has one row per value (`x`), seed, case and tenant. The tenant
`(all)` holds whole-system numbers.

## Findings

1. **Reuse isolation alone does not limit interference.** In every
   noisy-neighbour sweep `tenant_scoped` is identical to `global`.
2. **A shared pool needs several times more cache for the same protection.**
   With quotas the victim reaches 0.85 coverage at 1024 blocks; in a shared
   pool it reaches 0.64 at 3072.
3. **Interference in a shared pool grows with the neighbour's rate and with
   prefix length.** Slowdown goes from 1.1x to 4.6x as the noisy rate rises
   from 0.5 to 12 requests/s, and from 1.8x to 8.3x as prefixes grow from 128
   to 2048 tokens.
4. **Quotas fix prefill time, not queueing.** The victim's median prefill drops
   from 60 ms to 9 ms, but its 95th-percentile time to first token only drops
   from 255 ms to about 183 ms, because it still waits behind the noisy
   tenant's prompts.
5. **Borrowing gives idle capacity to the noisy tenant.** The heavy tenant
   does no better than under fixed quotas (0.47 coverage when it needs 640
   blocks); the noisy tenant ends up holding about 700 of 1200 blocks.
   Proportional share divides the idle space (0.63); fair share gives most of
   it to the tenant that reuses (0.88).
6. **Fair share has a cost.** It moves cache from whichever tenant writes
   more to whichever writes less, whether or not the writer is misbehaving. A
   legitimate tenant with 60% new prefixes drops from 0.68 to 0.48 reuse
   efficiency; a pure-reuse tenant slightly over its share drops from 0.74 to
   0.43 when its neighbour writes nothing.
7. **Fair share is insensitive to its half-life** between 5 s and 960 s in the
   three-tenant scenario.
8. **Reuse isolation is expensive when tenants really do send the same
   prefixes.** With half the requests using common prefixes, coverage is 0.85
   under `global` and 0.53 under every scoped policy, and sustainable
   throughput falls from 85 to 34 requests/s.
9. **Splitting a shared prompt's cost among its users is the most even rule.**
   Paying for it alone costs the first inserter as much as not sharing at all;
   a shared pool taxes the tenant that never uses the prompt; splitting does
   neither.

## Real-model measurement

Regenerate (about 25 minutes on four CPU cores; needs `pip install torch transformers`):

```bash
PYTHONPATH=src python3 -m kvcache.realrun --random-model smollm2-135m
```

**Setup.** The architecture of SmolLM2-135M (134.5 million parameters) with
random weights, on 4 CPU threads of a shared cloud machine. Latency and memory
depend on the architecture, not on the weight values, so the timings are valid
for that architecture; no real weights were available in the environment the
run was made in. The cache holds 256 blocks of 16 tokens, which is 189 MB of
real tensors (46 KB per token). The victim reuses 8 prefixes of 192 tokens;
the noisy tenant sends a new one each request at four times the rate; 3 seeds.

**Calibration.** Timing prompts of 64 to 512 tokens with none, half or all of
the prompt cached gives 0.64 ms per computed token, 0.005 ms per reused token
and 39 ms per request (R squared 0.99). That cost model, which never saw the
experiment's requests, predicts their individual latencies with a median error
of 11%.

**Measured against simulated, victim tenant:**

| Policy | Coverage | Mean prefill, measured | Mean prefill, simulated | TTFT p95, measured | TTFT p95, simulated |
|---|---|---|---|---|---|
| `global` | 0.27 | 158 ms | 160 ms | 581 ms | 616 ms |
| `tenant_scoped` | 0.27 | 151 ms | 160 ms | 579 ms | 616 ms |
| `fixed_quota` | 0.60 | 109 ms | 106 ms | 502 ms | 510 ms |
| `borrowing` | 0.60 | 108 ms | 106 ms | 519 ms | 510 ms |
| `proportional` | 0.60 | 109 ms | 106 ms | 504 ms | 510 ms |
| `fair_share` | 0.72 | 92 ms | 86 ms | 430 ms | 476 ms |

10. **The simulator's latency model holds on a real model.** With three fitted
    numbers it predicts the measured mean prefill within 6% and the
    95th-percentile time to first token within 11% for every policy, and the
    ordering of the policies is the same.

**What this does and does not show.**

- Coverage is identical in both columns by construction: the same cache code
  makes the eviction decisions. The measurement checks the latency model, the
  correctness of reusing stored tensors, and the memory accounting, not the
  eviction behaviour.
- Timing on a shared machine drifts. `global` and `tenant_scoped` do exactly
  the same thing in this experiment and still differ by 5% (158 ms and 151 ms).
  Differences smaller than that are noise.
- Only about 60 victim requests per seed are measured, so tail latency is
  rough. The 95% confidence interval on the victim's TTFT p95 is around
  plus or minus 100 to 400 ms.
- One small model, CPU only, random weights, one request at a time. Absolute
  latencies say nothing about a production GPU server.

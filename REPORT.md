# Tenant-Aware Prefix Caching for Multi-Tenant LLM Serving

## Summary

A shared LLM server can cache the key/value (KV) states of prompt prefixes so
that repeated prefixes are not recomputed. When several tenants share that
cache, two separate questions arise: may one tenant *reuse* another's entries,
and may one tenant *evict* another's entries. This project builds a prefix
cache with six interchangeable policies, a workload generator, a trace-driven
simulator, and a small serving engine that stores real KV tensors, and uses
them to compare the policies.

The main findings are:

1. **Reuse isolation does not limit interference.** Restricting reuse to the
   same tenant, while leaving capacity shared, behaves exactly like a fully
   shared cache when a noisy tenant is present. The well-behaved tenant's
   prompt preparation is up to 4.6 times slower than when it runs alone.
2. **Capacity protection works, at a cost in utilization.** Fixed quotas remove
   the interference completely but left a quarter of the cache empty in a
   three-tenant test.
3. **Borrowing, as proposed, has a weakness.** It fills the cache again, but
   the idle capacity goes to the noisy tenant, not to the tenant that could
   use it. Proportional sharing fixes part of this.
4. **A Slurm-style decayed fair share fixes most of the rest, but is not
   free.** It takes cache from whichever tenant writes more, whether or not
   that tenant is misbehaving.
5. **When a prefix is safe to share, who is charged for it matters.**
   Splitting its cost among the tenants that use it avoids both an unlucky
   payer and a tax on tenants that do not use it.
6. **The simulator's latency model holds on a real model.** With three
   calibrated numbers it predicts measured mean latency within about 6%.

Most results come from a simulator and are limited to cache allocation and
eviction behaviour under a simple cost model. The project does not claim
complete privacy or security.

## 1. Motivation and research question

Caching the KV states of a prompt prefix lets a server skip the computation
for that prefix the next time it appears. In a multi-tenant service this
raises two problems. Reuse across tenants is not always appropriate, because a
faster response reveals that someone else recently sent the same prefix. And
tenants compete for limited cache capacity: a tenant sending many unique
prompts can evict another tenant's frequently reused prefixes.

The question investigated is:

> How can a shared LLM service enforce tenant-aware prefix reuse and limit
> cache interference while retaining the performance benefits of caching?

Throughout the report two kinds of isolation are kept apart:

- **Reuse isolation:** tenant B cannot hit entries created by tenant A.
- **Capacity isolation:** tenant B's requests cannot evict tenant A's entries.

## 2. Background and related work

**Prefix caching in serving engines.** vLLM divides KV memory into fixed-size
blocks and identifies each block by a hash of its tokens chained with the
previous block's hash, so identical prefixes map to identical blocks [1]. The
cache is a single pool with least-recently-used eviction. vLLM offers a
per-request `cache_salt` that is mixed into the hash, which gives reuse
isolation when a gateway sets a different salt per tenant [1]. It does not
partition capacity.

**Leakage through reuse.** Sharing KV caches between users creates a timing
side channel: a response that arrives faster than expected reveals a cache
hit, and prompts can be recovered by probing [2]. Proposed defences include
selective sharing that isolates only sensitive content [3]. This project takes
reuse boundaries as a requirement and studies what remains: interference
through shared capacity.

**Multi-tenant cache allocation.** The problem of dividing one cache among
tenants is well studied outside LLM serving. Memshare gives each tenant a
reserved amount of memory and pools the rest [4]; this is the model the
project's borrowing policy follows. FairRide studies fair allocation when
tenants share cached data, and shows that isolation, efficiency and resistance
to gaming cannot all be had at once [5]; this is the shared-prefix accounting
problem of Section 3.3. Slurm's fair-share scheduling lowers a user's priority
according to recent usage that decays over time [6]; the project's fair-share
policy applies the same idea to cache space.

## 3. Design

### 3.1 The cache

A prompt is cut into blocks of 16 tokens. A block's key is a SHA-256 hash of
its tokens and the previous block's key, so a key identifies the whole prefix
up to that block. A trailing partial block is not cached. Capacity is counted
in blocks.

The cache delegates two decisions to a policy object:

- **Scope:** which namespace a tenant's prompts hash into. A shared namespace
  allows reuse across tenants; a per-tenant namespace prevents it, because the
  hash chain starts from a value derived from the tenant's identity.
- **Choose:** when a tenant needs one more block, whether it may have one and
  whose block is evicted to make room.

The tenant's identity must come from a trusted source. In the server it is
derived from the API key; nothing in the request body can change it.

Each tenant has its own recency list. When a request is served, its blocks are
marked as used from last to first, so a block is always evicted before the
blocks it depends on and no cached block is left unreachable.

### 3.2 Policies

| Policy | Reuse | Capacity |
|---|---|---|
| `global` | shared by all | one pool, least recently used evicted first |
| `tenant_scoped` | per tenant | one pool, least recently used evicted first |
| `fixed_quota` | per tenant | hard cap per tenant; unused space stays empty |
| `borrowing` | per tenant | reserved share per tenant; free space may be used by anyone; when full, a tenant within its reservation reclaims from tenants over theirs, and tenants over their reservations compete by recency |
| `proportional` | per tenant | a weight per tenant; when full, the tenant holding the most space per unit of weight gives up a block |
| `fair_share` | per tenant | proportional, with each weight multiplied by `2^-(U/S)`, where `U` is the tenant's share of recent cache writes (exponentially decayed) and `S` its share of the total weight |

The first four are the configurations in the proposal. The last two were added
in response to feedback that proportional-share policies, as in Slurm, belong
in the comparison.

Two guarantees are enforced by tests on randomised workloads:

- Under `borrowing`, a tenant holding no more than its reservation never loses
  a block to another tenant.
- Under `proportional`, a tenant holding no more than its weighted share of the
  capacity never loses a block to another tenant.

With two tenants and reservations covering the whole cache, `borrowing` and
`proportional` make identical decisions. They differ only when three or more
tenants compete for idle space.

### 3.3 Sharing public prefixes

Some prefixes are safe to share, for example a system prompt common to all
tenants. The server operator can register such a prefix as public. Its blocks
are hashed in the shared namespace, and the tenant's identity is mixed into the
chain at the point where a prompt leaves the public prefix, so everything
after it is private again.

A shared block still occupies space, and under a policy with per-tenant
accounting someone must be charged for it. Three rules are implemented:

| Rule | Who is charged | Consequence |
|---|---|---|
| `first_inserter` | the tenant whose request created the block | others reuse it for free, and lose it when the payer evicts it |
| `split` | every tenant that uses it, in equal parts | the block survives while anyone still uses it |
| `shared_pool` | nobody; it lives in capacity set aside for public prefixes | every tenant's own allocation shrinks, including tenants that never use it |

## 4. Implementation

Everything is written in Python.

| Component | Role |
|---|---|
| `hashing.py`, `cache.py`, `policies.py` | the cache, the six policies and the charging rules |
| `workload.py` | synthetic tenants and request streams |
| `sim.py`, `experiments.py`, `sweeps.py`, `plots.py` | simulator, scenarios, parameter sweeps and figures |
| `engine.py` | serving engine that stores real KV tensors in the cache |
| `server.py` | HTTP server with API-key tenants |
| `realrun.py` | calibration, measurement on a model, comparison with the simulator |

The engine is a small serving loop built on Hugging Face `transformers`. For
each prompt it asks the cache which leading blocks are stored, joins their
tensors into the model's past state, runs the model on the remaining tokens,
and offers the newly computed blocks to the cache. The simulator and the
engine use the same cache code.

The test suite has 238 tests. The ones that matter most for the claims in this
report check that:

- tenant-scoped policies never return a block created by another tenant, on
  thousands of randomised requests, with and without public prefixes;
- capacity is never exceeded and the charges to all tenants always add up to
  the space in use;
- the two protection guarantees of Section 3.2 hold;
- the engine's output with cached blocks equals its output computed from
  scratch;
- the memory held by the engine equals the number of cached blocks times the
  size of a block, and evicted tensors are freed;
- the server takes the tenant from the API key and ignores a `tenant` field in
  the request body.

## 5. Evaluation method

### 5.1 Workloads

A prompt has up to three parts: a public system prompt, a prefix, and a suffix
that is new on every request. Tenants differ in where the prefix comes from:

- a **benign** tenant always reuses one of a small set of private prefixes;
- a **noisy** tenant sends a brand-new prefix on every request;
- a **mixed** tenant does some of each.

Arrivals are Poisson. Each tenant draws from its own random stream, so a
tenant's requests are identical whether it runs alone or with others. This
makes the "no interference" baseline exact: the same tenant, the same requests,
the same policy and share of the cache, with every other tenant silent.

### 5.2 Simulator

The simulator replays a workload against the cache and converts the outcome
into latency:

```
prefill = overhead + computed tokens x cost per computed token
                   + reused tokens   x cost per reused token
```

Requests are served one at a time in arrival order, so the time to first token
(TTFT) is the prefill time plus any time spent waiting behind earlier
requests. Both are reported, because they answer different questions: prefill
shows the cache's direct effect, and TTFT adds the queueing that slow prefills
cause for everyone behind them. Default costs are 0.1 ms per computed token,
0.002 ms per reused token and 2 ms per request.

### 5.3 Metrics

| Metric | Meaning |
|---|---|
| Coverage | fraction of prompt tokens served from the cache |
| Prefill, TTFT | mean, median, 95th and 99th percentile |
| Slowdown | mean prefill with other tenants present, divided by mean prefill alone |
| Cache in use | average fraction of the capacity that holds something |
| Throughput | request rate the server could sustain at the observed prefill times |
| Blocks lost | blocks a tenant had evicted to make room for another tenant |

Every sweep point was run with 5 seeds. Figures show means with 95% confidence
intervals. Where two policies gave identical numbers they are drawn as one
line and named together with `=`; `≈` marks lines too close to tell apart.

### 5.4 Real-model measurement

The noisy-neighbour experiment was also run on the engine. The model has the
architecture of SmolLM2-135M (134.5 million parameters) with **random
weights**, because real weights could not be downloaded in the environment
used. Latency and memory depend on the architecture and not on the weight
values, so the timings are valid for that architecture; the generated text is
meaningless. The run used 4 CPU threads on a shared cloud machine, a cache of
256 blocks (189 MB of tensors, 46 KB per token) and 3 seeds.

Before the experiment, a calibration pass timed prompts of 64 to 512 tokens
with none, half or all of the prompt cached, and fitted the simulator's three
costs to those timings. The experiment's own requests were not used in the
fit.

## 6. Results

### 6.1 Reuse isolation does not limit interference

The main experiment pairs a benign victim, which reuses 12 prefixes of 512
tokens (384 blocks), with a noisy tenant sending new prefixes at five times
the victim's rate. The most coverage the victim can reach is 0.89, because the
64-token suffix is always new.

![Victim coverage and prefill time against cache capacity](results/figures/cache_pressure.png)

`tenant_scoped` and `global` are identical in every noisy-neighbour
experiment. With a 1024-block cache the victim's coverage is 0.31 under both,
against 0.85 with quotas, and its prefill is 4.5 times slower than when it runs
alone. A larger cache helps a shared pool only slowly: at 3072 blocks, eight
times what the victim needs, its coverage is still 0.64, while with quotas it
reaches the maximum at 1536 blocks.

![Victim coverage and slowdown against the noisy tenant's request rate](results/figures/noisy_rate.png)

In a shared pool the damage grows with the neighbour's request rate: the
victim's slowdown rises from 1.1 to 4.6 as the noisy tenant goes from 0.5 to
12 requests per second. It also grows with prefix length, from 1.8 at 128
tokens to 8.4 at 2048 tokens with cache pressure held constant, because each
lost entry costs more to recompute. Under every policy with capacity
protection the victim's coverage stays at 0.85 or above whatever the
neighbour's rate.

The slowdown of 1.2 shown for `borrowing` and `proportional` is not
interference. Running alone under those policies the victim may use the whole
cache, so its baseline is better than under `fixed_quota`.

### 6.2 Median and tail latency

![Victim latency percentiles by policy](results/figures/latency_percentiles.png)

Capacity protection reduces the victim's median prefill from 60 ms to 9 ms.
Its effect on time to first token is smaller: the 95th percentile falls from
255 ms to about 183 ms. The victim still waits in the queue behind the noisy
tenant's prompts, all of which are computed in full. Cache isolation does not
isolate compute.

### 6.3 Who gets idle capacity

Three tenants share 1200 blocks, an even share of 400 each. A heavy tenant
reuses more prefixes than fit in its share, a light tenant holds about 100
blocks, and a noisy tenant never reuses anything.

![Heavy tenant coverage and noisy tenant's holdings](results/figures/heavy_demand.png)

When the heavy tenant needs 640 blocks:

| Policy | Heavy tenant's coverage | Blocks held by the noisy tenant | Cache in use |
|---|---|---|---|
| `global`, `tenant_scoped` | 0.35 | about 890 | 100% |
| `fixed_quota` | 0.47 | 400 | 75% |
| `borrowing` | 0.47 | 697 | 100% |
| `proportional` | 0.63 | 550 | 100% |
| `fair_share` | 0.88 | 147 | 100% |

`borrowing` restores full use of the cache but gives the heavy tenant nothing:
its coverage is the same as under fixed quotas. The light tenant's idle space
is contested by recency, and the noisy tenant's blocks are always the most
recent. This shows that "cache in use" is a poor measure of utilization. The
cache is full under `borrowing`, but with blocks that will never be read
again.

`proportional` divides the idle space by weight, so the heavy tenant gets half
of it. `fair_share` reduces the noisy tenant's weight because of its heavy
writing, and the heavy tenant gets nearly everything it needs.

### 6.4 The cost of fair share

`fair_share` was the best policy in the previous section, so a scenario was
built to look for its cost. Two legitimate tenants share 1024 blocks at the
same request rate. A steady tenant only reuses, and needs slightly more than
half of the cache. An explorer reuses 6 prefixes but also sends a varying
share of requests with a new prefix, as an application attaching documents to
questions would.

![Reuse efficiency of two legitimate tenants](results/figures/diverse_tenant.png)

`fair_share` moves cache from whichever tenant writes more to whichever writes
less. When 60% of the explorer's requests are new, the fraction of its
reusable tokens that hit falls from 0.68 under `proportional` to 0.48 under
`fair_share`, while the steady tenant rises from 0.74 to 0.93. When the
explorer sends nothing new the effect reverses: the steady tenant, which
misses occasionally because it is slightly over its share, is the heavier
writer and falls from 0.74 to 0.43. The policy cannot tell a noisy tenant from
a legitimate one with a varied workload, and it has no fixed floor: its
guarantee is relative to weights that move.

The half-life over which past writes are forgotten had no visible effect in
the three-tenant scenario between 5 and 960 seconds.

### 6.5 The cost of reuse isolation

The experiments above contain no content shared between tenants, so `global`
has no advantage in them. To measure what reuse isolation gives up, four
benign tenants draw some of their prefixes from a pool common to all of them,
without that pool being registered as public.

![System coverage and throughput against the share of common prefixes](results/figures/reuse_cost.png)

When half of the requests use a common prefix, coverage is 0.85 under `global`
and 0.53 under every tenant-scoped policy, and the request rate the server
could sustain falls from 85 to 34 per second. Each tenant stores its own copy
of the common prefixes, and the copies do not fit. This is the price of
closing the reuse side channel, and the motivation for sharing prefixes that
are known to be public.

### 6.6 Charging for a shared prefix

Four tenants have fixed quotas of 128 blocks. Three of them start every prompt
with the same system prompt; the fourth, the loner, does not use it.

![Prefill time of the worst-off prompt user and of the non-user](results/figures/prompt_length.png)

With a 1536-token system prompt, registering it as public raises the
sustainable request rate from 38 to between 54 and 57 per second, depending on
the rule. The rules differ in who bears the cost:

| Rule | Worst-off prompt user, mean prefill | Loner, mean prefill |
|---|---|---|
| not shared | 30.3 ms | 14.5 ms |
| `first_inserter` | 30.0 ms | 14.5 ms |
| `split` | 19.3 ms | 14.5 ms |
| `shared_pool` | 18.0 ms | 17.2 ms |

Under `first_inserter` the tenant that happened to cache the prompt first is
no better off than if nothing were shared, and which tenant that is depends on
arrival order. Under `shared_pool` the prompt users do best, but the loner
loses allocation to a prefix it never uses. `split` charges only the users and
is close to the best outcome for both groups.

### 6.7 Measurement on a real model

The calibration gave 0.64 ms per computed token, 0.005 ms per reused token and
39 ms per request, fitting the calibration timings with an R squared of 0.99.
That cost model predicted the latency of the experiment's 7,668 individual
requests with a median error of 11%.

![Measured latency on the model against the simulator's prediction](results/figures/real_vs_simulated.png)

| Policy | Victim coverage | Mean prefill, measured | Mean prefill, simulated | TTFT p95, measured | TTFT p95, simulated |
|---|---|---|---|---|---|
| `global` | 0.27 | 158 ms | 160 ms | 581 ms | 616 ms |
| `tenant_scoped` | 0.27 | 151 ms | 160 ms | 579 ms | 616 ms |
| `fixed_quota` | 0.60 | 109 ms | 106 ms | 502 ms | 510 ms |
| `borrowing` | 0.60 | 108 ms | 106 ms | 519 ms | 510 ms |
| `proportional` | 0.60 | 109 ms | 106 ms | 504 ms | 510 ms |
| `fair_share` | 0.72 | 92 ms | 86 ms | 430 ms | 476 ms |

The simulator's prediction is within about 6% of the measured mean prefill and
within 11% of the measured 95th-percentile TTFT for every policy, and the
ordering of the policies is the same.

Three points limit what this shows. Coverage is identical in the two columns
by construction, because the same cache code makes the eviction decisions; the
measurement validates the latency model, the correctness of reusing stored
tensors and the memory accounting, not the eviction behaviour. Timing on a
shared machine drifts: `global` and `tenant_scoped` do exactly the same thing
here and still differ by 5%. And only about 60 victim requests per seed were
measured, so the tail figures carry confidence intervals of roughly 100 to 400
ms.

## 7. Discussion

**When is reuse isolation insufficient?** For interference, always. It closes
the reuse side channel but leaves a tenant's performance entirely dependent on
its neighbours' behaviour. It also has a cost of its own when tenants send
identical content (Section 6.5).

**Does capacity protection help at an acceptable utilization cost?** It
removes cache interference in every experiment. The utilization cost depends
on the policy:

| Policy | Protection | Idle capacity | Main weakness |
|---|---|---|---|
| `fixed_quota` | fixed floor | wasted | a tenant can never use more than its quota |
| `borrowing` | fixed floor | goes to the most recent writer | idle space is captured by noisy tenants |
| `proportional` | fixed floor | divided by weight | a noisy tenant still gets its proportional part |
| `fair_share` | floor that moves with behaviour | goes to tenants that write less | penalises legitimate tenants with varied workloads |

No policy is best on every count. `proportional` is the most defensible
default: it keeps a fixed guarantee, wastes nothing, and divides idle space
predictably. `fair_share` performs best against a noisy tenant but gives up
the fixed guarantee.

**Shared prefixes.** Sharing a prefix that is safe to share recovers much of
what reuse isolation costs. Splitting the charge among users is the fairest of
the three rules tested, in the sense that no tenant pays for something it does
not use and no tenant pays for everyone.

**What the cache cannot fix.** Even with perfect capacity isolation the victim
waits behind its neighbour's requests. Tail time to first token is dominated
by this queueing, which is a scheduling problem and outside the scope of a
cache policy.

## 8. Privacy considerations

Tenant-scoped policies prevent one tenant from reusing another's private
entries; this is tested. Public prefixes are a deliberate exception that only
the operator can create.

A second channel remains and was analysed but not measured. A tenant can
observe whether its *own* entries were evicted, and in any policy that shares
capacity this depends on what other tenants are doing. A tenant could cache a
prefix, wait, and request it again to learn how busy its neighbours are. This
reveals activity, not content. It exists under `tenant_scoped`, `borrowing`,
`proportional` and `fair_share`, and not under `fixed_quota`, where a tenant's
cache state depends only on its own requests. The sharing that improves
utilization is the same sharing that creates this channel. Shared queueing
leaks load in a similar way under every policy.

The project does not claim complete privacy or security. Timing side-channel
attacks on reuse were not reproduced.

## 9. Limitations

- **Mostly simulated.** The simulator serves one request at a time with a
  linear cost model. Real engines batch requests, and attention cost is not
  exactly linear in the number of computed tokens.
- **One small model, random weights, CPU.** The real-model run confirms the
  latency model for one architecture. Absolute latencies say nothing about a
  production GPU server.
- **Synthetic workloads.** The noisy tenant never repeats anything and the
  benign tenant always does. Real workloads lie between these, and the gaps
  between policies would be smaller.
- **Equal weights.** All experiments divide capacity evenly. Unequal weights
  are implemented and tested but not evaluated.
- **No adversary.** Tenants do not try to game the policies, for example by
  writing less to raise their fair-share weight.
- **Engine integration.** The engine is a purpose-built serving loop, not an
  existing engine such as vLLM. It copies tensors where a production engine
  would share memory pages.

## 10. Future work

- Measure the eviction-based activity channel, and whether a fixed floor plus
  a small shared pool keeps most of the utilization while bounding the leak.
- Combine a fixed floor with a fair-share rule for the borrowed space only, to
  keep a guarantee while still favouring tenants that reuse.
- Evaluate with real request traces and with batched serving on a GPU.
- Study tenants that adapt their behaviour to the policy.

## 11. Reproducing the results

Tests:

```bash
python3 -m pytest -q
```

All simulator sweeps and figures (about four minutes on four cores):

```bash
PYTHONPATH=src python3 -m kvcache.sweeps all --seeds 5 --out results
```

```bash
PYTHONPATH=src python3 -m kvcache.plots --results results
```

The real-model measurement (about 25 minutes on four cores):

```bash
PYTHONPATH=src python3 -m kvcache.realrun --random-model smollm2-135m
```

Per-seed data for every figure is in `results/`.

## References

1. vLLM documentation, "Automatic Prefix Caching" design notes. https://docs.vllm.ai/en/latest/design/prefix_caching/
2. L. Song et al., "The Early Bird Catches the Leak: Unveiling Timing Side Channels in LLM Serving Systems." arXiv:2409.20002.
3. "Selective KV-Cache Sharing to Mitigate Timing Side-Channels in LLM Inference" (SafeKV). arXiv:2508.08438.
4. A. Cidon, D. Rushton, S. M. Rumble and R. Stutsman, "Memshare: a Dynamic Multi-tenant Key-value Cache." USENIX ATC 2017.
5. Q. Pu, H. Li, M. Zaharia, A. Ghodsi and I. Stoica, "FairRide: Near-Optimal, Fair Cache Sharing." USENIX NSDI 2016.
6. Slurm Workload Manager documentation, "Multifactor Priority Plugin" (fair-share factor). https://slurm.schedmd.com/priority_multifactor.html

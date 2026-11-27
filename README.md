# refcnt-eviction

> Reference-count-aware KV cache eviction for LLM serving under prefix caching.

Under vLLM **prefix caching**, a physical KV block can be shared by multiple concurrent requests (`ref_cnt > 1`), and the block pool only reclaims a block when its `ref_cnt` reaches zero. Existing eviction methods (KV-Compress, PagedEviction, H2O, SnapKV) score blocks from a **single-request** view and ignore this — so **evicting a shared block frees no memory**, yet still degrades the evicting request's quality.

`RefCntAwarePolicy` fixes this with a one-line ordering change: **evict freeable blocks (`ref_cnt == 1`) before shared blocks (`ref_cnt > 1`)**. This keeps eviction efficiency (`freed / evicted`) at ~100% instead of collapsing to the unique-block fraction.

## The core idea

A block's *importance* (request-level attention) and its *freeability* (system-level `ref_cnt`) are decoupled under prefix caching. Eviction must be aware of the latter:

| eviction target | ref_cnt | memory effect |
|---|---|---|
| unique block | 1 | freed immediately (Δ = 1 block) |
| shared block | M > 1 | `ref_cnt` decremented, **freed nothing** (Δ = 0) |

## Usage

```python
from refcnt_eviction import RefCntAwarePolicy

policy = RefCntAwarePolicy(block_size=16)
# scores: per-token importance [seq_len]
# block_ref_cnt: reference count of each middle block
result = policy.select(scores, seq_len, budget, block_ref_cnt=[1, 8, 1, 1])
# shared block (ref_cnt=8) is kept; freeable blocks are evicted first
```

`block_ref_cnt` is optional — omit it (or pass all `1`s) and the policy reduces to plain block-level top-K.

## Results (Qwen2.5-7B + Llama-3.1-8B, vLLM 0.19.0)

| evidence | result |
|---|---|
| **analysis** | blind efficiency 100% → 5–10% as shared-prefix fraction → 95% |
| **live vLLM** | free shared block Δ=0, free unique block Δ=1 |
| **workload (M=8)** | blind 64 evictions → 0 freed (**0%**); aware → 100% |
| **quality (perplexity)** | aware masks 1.8–3.1× fewer tokens; ppl gap grows to +2.31 (Qwen) / +3.09 (Llama) |
| **LongBench QA** | aware accuracy loss is 1/3 of blind (−0.012 vs −0.040 F1) |

![eviction efficiency vs shared-prefix fraction](figures/efficiency.png)
![memory-quality frontier under prefix caching](figures/quality.png)

## Reproduce

- `examples/analysis.py` — analytic efficiency bound (no GPU)
- `examples/live_vllm.py` — real vLLM ref_cnt semantics (Δ=0 vs Δ=1)
- `examples/workload.py` — M=8 workload, 0% vs 100% efficiency
- `examples/quality.py` — perplexity frontier (transformers)
- `examples/throughput.py` — decode speedup from freed blocks
- `examples/longbench.py` — LongBench QA accuracy

## Paper

See [`docs/paper.md`](docs/paper.md) (draft) and [`docs/finding.md`](docs/finding.md).

## Install & test

```bash
pip install -e .          # core (torch only)
pip install -e ".[dev]"   # + pytest
pytest
```

## License

[Apache-2.0](LICENSE)

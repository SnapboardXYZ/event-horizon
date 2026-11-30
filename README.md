# EVENT HORIZON

**Out-of-Core 2.8-Trillion-Parameter (`104B` Active) 4-Bit `MXFP4` Inference Engine**

`Event Horizon` streams Moonshot AI's **2.8T `Kimi-K3.1-Pro`** (`93` layers — `1` dense + `92` MoE, `896` routed experts/layer, `top_k = 16` + `1` shared expert) out-of-core from a single consumer NVMe SSD across `64 GB` host DDR4, `2× NVIDIA Tesla V100 32GB` (`HBM2`), and an auxiliary `RTX 3060 12GB` running a lossless `F16` `D-Spark` speculative drafter.

---

## Hardware & Throughput Reality Check

Running a `2.8T`-parameter frontier MoE locally normally requires `1.5–2.0 TB` of cluster RAM (`~$38,000+`), while naive disk streaming runs at `~0.4 tok/s`:

| System | Total Memory | Hardware Cost | Server Decode | 3s-Peak Decode | Boot / Load |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **4× Apple Mac Studio (`M5 Ultra`, `512 GB` × 4)** | `2,048 GB` Unified RAM (`1.56 TB` uncut) | `~$38,000+` | `2.81 tok/s` | `3.77 tok/s` (CLI) | `179 s` |
| **Stock Disk Streaming** | Consumer RAM + NVMe | `~$2,000` | `~0.40 tok/s` | — | — |
| **Event Horizon (`V20` Single-NVMe Workstation)**<br>`2× Tesla V100 32GB` + `RTX 3060 12GB` + `64 GB DDR4` + `1× 2TB QLC NVMe` | `76 GB` VRAM + `64 GB` DDR4<br>(`785.1 GB` 4-bit `MXFP4` `256n` slabs) | **`~$2,200`** | **`1.37 – 2.10 tok/s` sustained** | **`2.46 – 3.22 tok/s`** | **`65 – 80 s`** |

On **`1/30th` the system RAM** and **`~1/17th` the hardware cost**, `Event Horizon` delivers **`3.5×–5.2×` faster SSD streaming** while passing **single-turn and multi-turn XTML agentic file-edit gates (`exact_match=True`, `func_ok=True`)** and **`25 / 30` (`83.3%`; `19 / 20 = 95%` on standalone modules)** zero-CoT executed Python software-engineering unit tests.

---

## Measured Benchmarks

### `V20` Engine Upgrades (Zero-Bounce `O_DIRECT` + `512n` Block `L1` + `100%` Zero-Copy Pinned `L2`)

| Benchmark / Probe | Result | Sustained Speed | 3s-Peak | CPU `memcpy` | Zero-Copy PCIe DMA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gate 0 (`pi` XTML Single-Turn Tool Call via `:8045`)** | **PASS** (`read /etc/hostname`) | `1.05 – 1.14 tok/s` | — | `98 – 140 ms/step` | `3.5 – 5.5 GiB/step` |
| **Gate 1 (Multi-Turn `read` → Exact-Match `edit` Loop)** | **PASS** (`exact_match=True`, `7/7` asserts, `70%` KV reuse) | `1.05 – 1.21 tok/s` | `2.08 tok/s` | `98 – 156 ms/step` | `3.2 – 3.9 GiB/step` |
| **450-Token `:8045` Server Decode (`77.6%` Draft Accept)** | **`6.51` verified tok/step** | **`2.10 tok/s`** | **`3.22 tok/s`** | **`106 – 120 ms/step` (`16 ms/tok`)** | **`5.5 – 6.2 GiB/step`** |
| **Cold Prompt Prefill (`462 – 509` tokens)** | `100%` `f16` MLA/DSA KV | **`5.51 – 6.36 tok/s`** | — | — | — |
| **Multi-Branch `--cache-ram` Prefix Resume (`580` tok)** | Evict slot 0 with Branch B → resume Branch A | **`22.06 s` TTFT** (vs `119.72 s` cold = **`5.4×`**) | — | — | — |

### Zero-CoT 30-Assertion Executed Python Suite (`benchmarks/v19_1_golden_swe_30.json`)

All 30 unit-test assertions run zero-CoT (`thinking = False`, `temperature = 0.0`, no retries) over the 92-layer `785.1 GB` 4-bit `MXFP4` checkpoint with `F16` `D-Spark` (`CUDA2`) + bounded `ngram-mod` (`4..8`):

| Stage / Benchmark | Pass Rate | Sustained Decode | 3s-Peak Decode | Prefill | Draft Acceptance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Task 1 (`TokenBucketLimiter` Bug-Fix)** | **`8 / 8` (`100.0%`)** | **`1.37 tok/s`** | **`2.23 tok/s`** | **`5.51 tok/s`** | `68.0%` (`5.34` tok/step) |
| **Warm-Module Iterative Edit (`peek`/`reset`)** | **Clean (`493` tok, 0 loops)** | **`1.20 tok/s`** | **`2.10 tok/s`** | `86%` KV reuse | **`84.7%` (`7.01` tok/step)** |
| **Task 2 (`TransactionalKVStore`)** | **`11 / 12` (`91.7%`)** | **`1.42 tok/s`** | **`2.58 tok/s`** | **`5.46 tok/s`** | `76.1%` (`5.57` tok/step) |
| **Task 3 (`Turn-2 Injectable-Clock TTL`)** | **`6 / 10` (`60.0%`, hit `1,800`-tok cap)** | **`1.35 tok/s`** | **`2.67 tok/s`** | `75.3%` KV reuse | **`78.3%` (`6.03` tok/step)** |
| **Total Zero-CoT 30-Test Suite** | **`25 / 30` (`83.3%`; `19/20 = 95%` Tasks 1–2)** | **`1.38 tok/s` mean** | **`2.67 tok/s` max** | **`5.51 tok/s` max** | **`74.1%` mean** |

---

## Core Architectural Breakthroughs (`V20`)

1. **4K-Aligned `256`-Neuron `MXFP4` Slab Geometry (`1,508.9 GB` → `785.1 GB`):**
   Offline CUDA importance sorting (`cuda/libmxfp4_slice.cu`) orders every expert's `3,072` neurons by coupled $\|W_{\text{down}}[:,j]\|_2 \cdot \|W_{\text{gate}}[j,:]\|_2$ energy, retains the strongest `1,536` neurons in native 4-bit `MXFP4`, and transposes `down_exps` into `6` contiguous `[256, 3584]` slabs (`487,424` bytes = `119 × 4,096` exact `O_DIRECT` physical sectors per slab).
2. **`512`-Neuron (`2`-Slab) Block-Addressed Dual-V100 HBM2 `L1` (`KIMI_BLOCK512_L1=1`):**
   Addressing V100 HBM2 banks in `512`-neuron virtual blocks (`ve = b * 896 + e`, `[3, 896]` `I32` slot map) triples HBM2 slot count (`6,440` pre-warmed blocks across `2× V100 32GB`), permanently pins Top-`16` `1,536n` specialists/layer in VRAM, seeds `22` extra `512n` hot helpers/layer (`38` specialists/layer in VRAM), and skips inactive `b = 1, 2` blocks across `up`, `gate`, and `down`.
3. **True Exclusive `L1`/`L2` Partitioning + `42–45.6 GiB` `100%` Zero-Copy Pinned DDR4 `L2`:**
   Eliminates `12.31 GiB` of duplicate Top-`16` slabs in host RAM, allocates `100%` of `L2` via `cudaMallocHost` (`0` unpinned slabs) for per-slab direct PCIe `cudaMemcpyAsync` (`3.8–6.2 GiB/step`), and guards pre-warmed Oracle ranks `16..145` with a 2-hit TinyLFU doorkeeper + `slot_dma_epoch` concurrency fencing.
4. **Zero-Bounce `io_uring` `O_DIRECT` Into Pinned Staging:**
   Cold NVMe misses sort in strictly ascending `(shard_fd, LBA)` order and DMA via `io_uring` `O_DIRECT` straight into `4096`-aligned `cudaMallocHost` staging buffers (`actual_src = stage_dst + (foff & 4095)`), cutting CPU `memcpy` from `884 ms/step` to `98–218 ms/step` (`16–40 ms/tok`).
5. **Exact GPU `DENOM_FIX` & Warp-Level Zero-Slot Early Exit (`mmvq.cu`):**
   Pruned cold tail experts map via collision-free per-batch bitmask coloring to dedicated zero slots (`channel_x >= zero_slot_start`), exiting at warp entry (`0` HBM2 reads) and renormalizing kept expert weights on GPU.
6. **Isolated `RTX 3060` `F16` `D-Spark` Speculation + Phase-Aware OpenAI/XTML Router (`:8045`):**
   - `CUDA2` `F16` `D-Spark` (`n_max = 6, p_min = 0.12`) + `ngram-mod` (`4..8`) verifies **`5.3–7.0` tokens per single 92-layer sweep**.
   - `common/sampling.cpp` switches to pure greedy (`DRY = 0.0`) on `REASONING_BUDGET_DONE` so `oldText`/`newText` agent file edits are never mutated by repetition penalties, while `scripts/kimi_pi_router.py` defaults non-tool coding/chat to fast zero-CoT (`thinking = False`) and automatically enables XTML reasoning on `tools` schemas or explicit `reasoning_effort`.

---

## Repository Structure

- `patches/llama-cpp-event-horizon-v20.patch` — Latest `V20` unified diff against upstream `ggml-org/llama.cpp` (`8ca5a8008b57aa39f2601546c0d07912045080a5`).
- `patches/llama-cpp-event-horizon-v19.1.patch` — Verified `V19.1` Golden Baseline unified diff.
- `cuda/libmxfp4_slice.cu` & `cuda/fast_slice_layer.cpp` — Offline CUDA `MXFP4` neuron importance sorter and `256`-slab repacker.
- `scripts/build_ranked_l2_plan.py` — Generates the `146`-specialist/layer Exclusive `L1`/`L2` prewarm plan.
- `scripts/start_v9_pi.sh` — Production launcher (`KIMI_BLOCK512_L1=1`, `KIMI_PINNED_MIB=42500`, `CUDA0/CUDA1` V100s + `CUDA2` RTX 3060 `D-Spark` + `:8045` router).
- `scripts/kimi_pi_router.py` — Async zero-buffering SSE router & decoupled gear / XTML tool bridge.
- `scripts/run_v9_bench.py` — Gate 0 & Gate 1 agentic tool gates + Warm-Module edit + 30-assertion Zero-CoT Python suite.
- `benchmarks/v19_1_golden_swe_30.json` & `benchmarks/v19_1_bench.log` — Telemetry and raw logs from the `V19.1` Golden Baseline run.
- `docs/TECHNICAL_DESIGN.md` — Deep-dive architecture specification.

---

## Build & Launch (`sm_70` V100 + `sm_86` RTX 3060)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 8ca5a8008b57aa39f2601546c0d07912045080a5
git apply /path/to/event-horizon/patches/llama-cpp-event-horizon-v20.patch

cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70;86" \
  -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j 16

# Generate Exclusive L1/L2 prewarm plan and boot :8042 + :8045
python3 scripts/build_ranked_l2_plan.py
bash scripts/start_v9_pi.sh
```

## License

MIT (`LICENSE`).

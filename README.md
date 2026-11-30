# EVENT HORIZON

**Sub-Singularity 2.8-Trillion-Parameter (`104B` Active) 4-Bit `MXFP4` Inference Engine**

`Event Horizon` streams Moonshot AI's **2.8T `Kimi-K3.1-Pro`** (`92` MoE layers, `896` routed experts/layer, `top_k = 16` + `1` shared expert) out-of-core across a single NVMe SSD, `64 GB` host DDR4, `2× NVIDIA Tesla V100 32GB` (`HBM2`), and an auxiliary `RTX 3060 12GB` running a lossless `F16` `D-Spark` speculative drafter.

---

## Hardware & Throughput Reality Check

Running a `2.8T`-parameter frontier MoE locally normally requires `1.5–2.0 TB` of distributed cluster memory:

| System | Total Memory | Hardware Cost | Decode Throughput | Prompt Prefill |
| :--- | :--- | :--- | :--- | :--- |
| **4× Apple Mac Studio (`M3 Ultra`, `512 GB` × 4)** | `2,048 GB` Unified RAM | `~$40,000+` | **`~2.50 tok/s`** | In-RAM distributed |
| **Event Horizon (`V19.1` Single-NVMe Workstation)**<br>`2× Tesla V100 32GB` + `RTX 3060 12GB` + `64 GB DDR4` + `1× 2TB QLC NVMe` | `76 GB` VRAM + `64 GB` DDR4<br>(`785.1 GB` NVMe 256-slab `MXFP4`) | **`~$2,500`** | **`1.37 – 1.42 tok/s` sustained**<br>**`2.10 – 2.67 tok/s` 3s-peak** | **`5.46 – 5.51 tok/s`** |

On **less than `1/14th` the system RAM** and **`<1/15th` the hardware cost**, `Event Horizon` reaches **55%–107% of a `4× Mac Studio 512GB` cluster's token rate** while preserving native 92-layer agentic tool calling (`pi` XTML) and `83.3%` (`25/30`, `95%` on Tasks 1–2) zero-CoT software-engineering unit-test accuracy.

---

## Measured `V19.1` Golden Baseline (`benchmarks/v19_1_golden_swe_30.json`)

All benchmarks run zero-CoT (`thinking = False`, `temperature = 0.0`) over the full 92-layer `785.1 GB` `MXFP4` checkpoint with lossless `F16` `D-Spark` (`CUDA2`) + bounded `ngram-mod` (`4..8`):

| Stage / Benchmark | Pass Rate | Sustained Decode | 3s-Peak Decode | Prefill | Draft Acceptance | Zero-Copy PCIe DMA |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gate 0 (`pi` XTML Tool Call via `:8045`)** | **PASS** (`read /etc/hostname`) | `1.14 tok/s` (cold) | — | `2.14 tok/s` | `48.8%` (`4.15` tok/step) | `1,801 MiB/step` |
| **Task 1 (`TokenBucketLimiter` Bug-Fix)** | **`8 / 8` (`100.0%`)** | **`1.37 tok/s`** | **`2.23 tok/s`** | **`5.51 tok/s`** | `68.0%` (`5.34` tok/step) | `2,123 MiB/step` |
| **Warm-Module Iterative Edit (`peek`/`reset`)** | **Clean (`493` tok, 0 loops)** | **`1.20 tok/s`** | **`2.10 tok/s`** | `2.08 tok/s` (`86%` KV reuse) | **`84.7%` (`7.01` tok/step)** | `2,031 MiB/step` |
| **Task 2 (`TransactionalKVStore`)** | **`11 / 12` (`91.7%`)** | **`1.42 tok/s`** | **`2.58 tok/s`** | **`5.46 tok/s`** | `76.1%` (`5.57` tok/step) | `1,956 MiB/step` |
| **Task 3 (`Turn-2 Injectable-Clock TTL`)** | **`6 / 10` (`60.0%`)** | **`1.35 tok/s`** | **`2.67 tok/s`** | **`4.68 tok/s`** | **`78.3%` (`6.03` tok/step)** | `1,793 MiB/step` |
| **Total Zero-CoT 30-Test Suite** | **`25 / 30` (`83.3%`)** | **`1.38 tok/s` mean** | **`2.67 tok/s` max** | **`5.51 tok/s` max** | **`74.1%` mean** | **`~2.0 GiB/step`** |

---

## Core Architectural Breakthroughs

1. **4K-Aligned `256`-Neuron `MXFP4` Slab Geometry (`1,508.9 GB` → `785.1 GB`):**
   Offline CUDA importance sorting (`cuda/libmxfp4_slice.cu`) orders every expert's `3,072` neurons by coupled $\|W_{\text{down}}[:,j]\|_2 \cdot \|W_{\text{gate}}[j,:]\|_2$ energy and transposes `gate`, `up`, and `down` projections into `6` contiguous `256`-neuron slabs (`487,424` bytes = `119 × 4,096` exact `O_DIRECT` sectors per slab).
2. **`38.12 GiB` Zero-Copy `cudaMallocHost` PCIe DMA + `10.5 GiB` Hugepage Dynamic Clock `L2` (`107,563` Slabs):**
   - **Partial-Prefix Zero-Copy DMA (`pin_ptrs_local`):** Transfers any leading `cudaMallocHost`-resident slabs directly from host DDR4 into V100 HBM2 via `cudaMemcpyAsync` with **zero CPU `memcpy`** (`~2.0–2.55 GiB` per 92-layer step).
   - **4-Tier Oracle + Dynamic Clock Eviction (`scripts/build_ranked_l2_plan.py`):** Locks Top-`20` `1,536n` non-L1 specialists per layer permanently in Zero-Copy RAM (`score = 55000`) while dynamically adapting `74,443` slabs (`33.8 GiB`) across task-specific coding specialists (`33.6%–34.9%` L2 hit rate), guarded against async DMA/thread races by `slot_dma_epoch`.
3. **`18.6 GiB`/GPU Dual-V100 HBM2 `L1` with `warm_in_l1` Free Retention & GPU Register `slab_mask`:**
   - Any routed specialist (`0..15`) already resident in V100 HBM2 stays active at **zero PCIe/NVMe cost (`warm_in_l1`)**.
   - Per-slot `uint8_t slab_mask` gating + CUDA `zero_slot_start` & `ds_bits` scale-byte early exit (`mmvq.cu` / `ggml-cuda.cu`) eliminate wasted HBM2 reads on pruned tail experts and unrequested tail slabs, paired with exact GPU `DENOM_FIX` routing-weight renormalization.
4. **Isolated `RTX 3060` Lossless `F16` `D-Spark` Speculation + OpenAI/XTML `pi` Router:**
   - Dedicated `CUDA2` `F16` `D-Spark` (`n_max = 6, p_min = 0.12`) + bounded `ngram-mod` (`4..8`) verifies **`5.34–7.01` tokens per single 92-layer MoE sweep**.
   - `scripts/kimi_pi_router.py` exposes an OpenAI-compatible `:8045/v1/chat/completions` endpoint with dynamic Matryoshka gear shifting, native `<|tool_calls_section_begin|>` XTML tool calling, and `DRY` anti-clone sampling (`dry_multiplier = 0.8, dry_allowed_length = 8`).

---

## Repository Structure

- `patches/llama-cpp-event-horizon-v19.1.patch` — Unified diff against upstream `ggml-org/llama.cpp` (`8ca5a8008b57aa39f2601546c0d07912045080a5`).
- `cuda/libmxfp4_slice.cu` & `cuda/fast_slice_layer.cpp` — Offline CUDA `MXFP4` neuron importance sorter and `256`-slab repacker.
- `scripts/build_ranked_l2_plan.py` — Generates the `107,088`-slab (`128` specialists/layer) 4-tier Oracle + Dynamic L2 prewarm plan.
- `scripts/start_v9_pi.sh` — Production launcher for Dual-V100 `llama-server` (`:8042`) + `RTX 3060` `D-Spark` + `kimi_pi_router.py` (`:8045`).
- `scripts/kimi_pi_router.py` — Async zero-buffering SSE router & OpenAI/XTML bridge for `pi` CLI / IDE agents.
- `scripts/deploy_v19_1.sh` — End-to-end plan generation, CMake build, server launch, and health gate.
- `scripts/run_v9_bench.py` — Gate 0 XTML tool gate + Warm-Module edit + 30-assertion Zero-CoT Python SWE benchmark.
- `benchmarks/v19_1_golden_swe_30.json` & `benchmarks/v19_1_bench.log` — Complete telemetry and raw test logs from the `V19.1` Golden Baseline run.
- `docs/TECHNICAL_DESIGN.md` — Deep-dive specification of slab byte layout, Zero-Copy DMA, `slot_dma_epoch`, CUDA kernel modifications, and the **Phase-2 Lossless Roadmap (`2.8–3.4 tok/s` via Dual-Width V100 `L1` + `cudaHostRegister` Zero-Bounce `O_DIRECT`)**.

---

## Build & Launch (`sm_70` V100 + `sm_86` RTX 3060)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 8ca5a8008b57aa39f2601546c0d07912045080a5
git apply /path/to/event-horizon/patches/llama-cpp-event-horizon-v19.1.patch

cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70;86" \
  -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j 8

# Generate 4-tier L2 prewarm plan and boot :8042 + :8045
python3 scripts/build_ranked_l2_plan.py
bash scripts/start_v9_pi.sh
```

## License

MIT (`LICENSE`).

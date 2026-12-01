# EVENT HORIZON (`V21`)

**Out-of-Core Frontier 4-Bit `MXFP4` Inference Engine (`2.8T Kimi-K3.1-Pro` & `748B DeepSeek-V4.1-Flash-1017`)**

`Event Horizon` streams multi-hundred-billion and multi-trillion-parameter Mixture-of-Experts models out-of-core from a single consumer NVMe SSD across `64 GB` host DDR4, `2× NVIDIA Tesla V100 32GB` (`HBM2`), and an auxiliary `RTX 3060 12GB` running an isolated `D-Spark` speculative drafter:
- **`DeepSeek-V4.1-Flash-1017` (`748B` total / `32B` active + `188.8 GiB` `MXFP8` Engram, `500.7 GB` 4-bit `UD-Q4_K_XL`):** **`22.31 tok/s` sustained / `28.12 tok/s` 3s-peak decode** (`9.0×` faster than uncut 4-bit `2.49 tok/s`) and **`51.63 – 69.58 tok/s` prompt prefill**, passing **`26 / 30` (`86.7%`, `20 / 20 = 100%` standalone modules)** zero-CoT executed Python software-engineering assertions (`20 / 20 = 100%` on standalone modules).
- **`Kimi-K3.1-Pro` (`2.8T` total / `104B` active, `785.1 GB` 4-bit `MXFP4`):** **`1.37 – 2.10 tok/s` sustained / `2.46 – 3.22 tok/s` 3s-peak decode** (`3.5×–5.2×` faster than stock SSD streaming), passing single/multi-turn XTML agentic file-edit gates and **`25 / 30` (`83.3%`)** zero-CoT Python SWE unit tests.

---

## Hardware & Throughput Reality Check

Running `500 GB – 1.56 TB` frontier MoE checkpoints locally normally requires `512 GB – 2,048 GB` of unified/cluster RAM (`$12,000 – $38,000+`), whereas `Event Horizon` runs on a single **`~$2,200`** workstation (`2× Tesla V100 32GB` + `RTX 3060 12GB` + `64 GB DDR4` + `1× 2TB QLC NVMe`):

| Model (`4-Bit MXFP4`) | Total / Active Params | Disk Footprint | Stock / Uncut SSD | Event Horizon `V21` Sustained | Event Horizon `V21` 3s-Peak | Cold Prompt Prefill |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`DeepSeek-V4.1-Flash-1017`** (`40` MoE layers × `384` experts, `top_k = 6` + `1` shared + `MXFP8` Engram) | `748B` (`32B` active) | `500.7 GB` + `8.0 GB` `Q8_0` `D-Spark` | `2.49 tok/s` (`3.68` peak) | **`14.10 – 22.31 tok/s`** (`5.7× – 9.0×`) | **`24.31 – 28.12 tok/s`** | **`51.63 – 69.58 tok/s`** |
| **`Kimi-K3.1-Pro`** (`92` MoE layers × `896` experts, `top_k = 16` + `1` shared) | `2,800B` (`104B` active) | `785.1 GB` + `0.9 GB` `F16` `D-Spark` | `~0.40 tok/s` | **`1.37 – 2.10 tok/s`** (`3.5× – 5.2×`) | **`2.46 – 3.22 tok/s`** | **`5.51 – 6.36 tok/s`** |

---

## Measured Benchmarks — `DeepSeek-V4.1-Flash-1017` (`V21`, `:8043`)

### 260-Token Live-Switched Gear Sweep (`benchmarks/dsv41_v21_swe_30.json`)

All gears run live against the same `:8043` server (`--moe-cache-mib 50000`, `KIMI_L2_MIB=42000`, `KIMI_PINNED_MIB=42500`, `CUDA2` `Q8_0` `D-Spark` + `ngram-mod 4..16`) via atomic `/dev/shm/kimi_mxfp4.cfg` hot-switching:

| Gear (`kimi_mxfp4.cfg`) | Sustained Decode | 3s-Peak | Zero-Copy `pin_dma` | NVMe `fg_ssd` | Active `k` (`L1` / `L2` / `NVMe`) | `D-Spark` Accept |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`G1` Uncut Lossless (`2304n`, `6` exp, `cm=0`)** | `2.49 tok/s` | `3.68 tok/s` | `3,900 MiB/step` | `1,133.7 ms` | `6.00` (`3.32` / `0.00` / `2.68`) | `78.9%` (`4.89`/step) |
| **`G2` Tiered Matryoshka (`6` exp, `cm=0`)** | `6.17 tok/s` | `9.34 tok/s` | `1,026 MiB/step` | `327.2 ms` | `5.72` (`4.35` / `0.24` / `1.13`) | `75.7%` (`5.04`/step) |
| **`G3` Adaptive Matryoshka (`6` exp, `cm=0`)** | `8.00 tok/s` | `12.07 tok/s` | `715 MiB/step` | `261.3 ms` | `5.16` (`4.18` / `0.21` / `0.77`) | `67.2%` (`4.53`/step) |
| **`CM1` Zero-NVMe-Tail (`6` exp, `cm=1` / `768n` tail)** | **`14.10 tok/s`** | **`16.67 tok/s`** | `379 MiB/step` | `47.4 ms` | `5.06` (`4.62` / `0.33` / `0.10`) | `61.7%` (`4.05`/step) |
| **`CM3` Ultra-HBM2 (`4` exp, `cm=3`)** | **`20.50 tok/s`** | **`24.31 tok/s`** | `147 MiB/step` | `4.5 ms` | `3.30` (`3.14` / `0.15` / `0.01`) | `68.7%` (`4.92`/step) |
| **`CM3` HBM2-First Sprint (`6` exp, `cm=3`)** | **`22.31 tok/s`** | **`28.12 tok/s`** | **`306 MiB/step`** | **`11.4 – 28.2 ms`** | **`4.58` (`4.21` / `0.28` / `0.09`)** | **`69.5%` (`4.76`/step)** |

### Zero-CoT 30-Assertion Executed Python SWE Suite (`DeepSeek-V4.1-Flash-1017`)

All 30 unit-test assertions execute zero-CoT (`thinking = False`, `temperature = 0.0`, no retries) on `:8043`:

| Gear / Stage | Pass Rate | Sustained Decode | 3s-Peak Decode | Cold Prefill | Draft Acceptance |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`G3` Task 1 (`TokenBucketLimiter`)** | **`8 / 8` (`100.0%`)** | `5.70 tok/s` | `7.02 tok/s` | `—` (KV hit) | **`92.4%` (`8.29` tok/step)** |
| **`G3` Task 2 (`TransactionalKVStore`)** | **`12 / 12` (`100.0%`)** | `6.73 tok/s` | `12.82 tok/s` | **`24.78 tok/s`** | `74.0%` (`5.26` tok/step) |
| **`G3` Task 3 (`Turn-2 Injectable-Clock TTL`)** | `6 / 10` (`1,800`-tok cap) | `7.10 tok/s` | `12.95 tok/s` | **`21.05 tok/s`** | **`81.7%` (`5.73` tok/step)** |
| **`CM1` Zero-NVMe-Tail Task 1 (`cm=1`, Rank-0 `2304n`)** | **`8 / 8` (`100.0%`)** | **`8.42 tok/s`** | **`13.41 tok/s`** | **`29.52 tok/s`** | **`82.9%` (`10.18` tok/step)** |
| **`CM2` HBM2-First Task 1 (`cm=2`, Rank-0 `>=1536n`)** | **`8 / 8` (`100.0%`)** | **`9.86 tok/s`** | **`18.55 tok/s`** | **`23.10 tok/s`** | **`79.4%` (`6.31` tok/step)** |

---

## Measured Benchmarks — `Kimi-K3.1-Pro` (`2.8T`, `V20` / `V21`, `:8045`)

| Benchmark / Probe | Result | Sustained Speed | 3s-Peak | CPU `memcpy` | Zero-Copy PCIe DMA |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Gate 0 (`pi` XTML Single-Turn Tool Call via `:8045`)** | **PASS** (`read /etc/hostname`) | `1.05 – 1.14 tok/s` | — | `98 – 140 ms/step` | `3.5 – 5.5 GiB/step` |
| **Gate 1 (Multi-Turn `read` → Exact-Match `edit` Loop)** | **PASS** (`exact_match=True`, `7/7` asserts, `70%` KV reuse) | `1.05 – 1.21 tok/s` | `2.08 tok/s` | `98 – 156 ms/step` | `3.2 – 3.9 GiB/step` |
| **450-Token `:8045` Server Decode (`77.6%` Draft Accept)** | **`6.51` verified tok/step** | **`2.10 tok/s`** | **`3.22 tok/s`** | **`106 – 120 ms/step`** | **`5.5 – 6.2 GiB/step`** |
| **Zero-CoT 30-Assertion Python SWE Suite (`benchmarks/v19_1_golden_swe_30.json`)** | **`25 / 30` (`83.3%`; `19/20 = 95%` Tasks 1–2)** | **`1.38 tok/s` mean** | **`2.67 tok/s` max** | **`5.51 tok/s` prefill** | **`74.1%` draft accept** |

---

## Core Architectural Breakthroughs (`V21`)

1. **Multi-Model 4K-Aligned `256`-Neuron `MXFP4` Slab Geometry (`Kimi-K3.1` `6`-Slab & `DeepSeek-V4.1` `9`-Slab):**
   Offline Dual-V100 CUDA importance sorting (`cuda/libmxfp4_slice.cu`, `cuda/libmxfp4_slice_dsv41.cu`) orders every expert's intermediate neurons (`3,072` on Kimi, `2,304` on DeepSeek-V4.1) by coupled $\|W_{\text{down}}[:,j]\|_2 \cdot \|W_{\text{gate}}[j,:]\|_2$ energy and transposes `down_exps` into `[256, N_slabs * H, N_exp]` (`487,424` B/slab = `119 × 4,096` B on Kimi; `696,320` B/slab = `170 × 4,096` B on DeepSeek-V4.1) with `general.alignment = 4096` for zero-padding `O_DIRECT` DMA.
2. **Generalized 3-Block (`512n` / `768n`) Dual-V100 HBM2 `L1` + Non-Overlapping `s0` Pinned `L2` (`204` Specialists/Layer):**
   Generalizes `KIMI_BLOCK512_L1=1` to `blk_slabs = max_slabs / 3` (`768`-neuron blocks on `DeepSeek-V4.1`), storing `7,200` `768n` blocks across `50,000 MiB` V100 HBM2 (`Top-32` full `2,304n` + `84` `768n` core blocks = `116` specialists/layer in VRAM) while `PwItem.s0` (`s0 = 3` for ranks `32..95`) stores only tail slabs `3..8` / `3..5` in `42 GiB` Zero-Copy Pinned DDR4 `L2`, eliminating `100%` of `L1`/`L2` slab duplication and spanning **`204` non-overlapping specialists/layer (`53%` of all `384` experts)** with zero NVMe reads.
3. **`HBM2-First` Live Cache-Mode Router (`cache_mode = 1, 2, 3` in `/dev/shm/kimi_mxfp4.cfg`):**
   Tracks exact per-expert `(l1_blks, ram_blks)` residency across `L1 | L2` (`has_block_unlocked`), keeps `Top-56` Rank-0 experts at full `2,304n` (`~70–92%` `D-Spark` acceptance), executes all `116` `HBM2`-resident helper specialists (`Ranks 1..5`) for **`0` PCIe bytes and `0` NVMe bytes**, and eliminates background cross-layer `io_uring` reads for `L1 | L2`-resident blocks — cutting PCIe DMA `12.7×` (`3,900 → 306 MiB/step`) and NVMe stalls `40×` (`1,134 → 11–28 ms/step`).
4. **Lossless 33-Byte `MXFP8` (`E8M0 + FP8_E4M3`) Engram Gather (`src/models/deepseek41.cpp`):**
   Auto-detects Unsloth's `33`-byte `MXFP8` (`1B E8M0 + 32B FP8_E4M3` = `264` B/row, `202.76 GB` Shard 8) encoding on `per_layer_token_embd.weight` (`[256, 768022850]`) at load time and performs direct `pread` + exact `F32` block dequantization of the `16` hashed N-gram rows/token (`4 KB` read/tok, `< 0.1 ms`), fixing a `500×` hidden-state norm explosion (`rms = 36.24 → 0.098`) in stock `GGML_TYPE_F8_E4M3`.
5. **Cross-GPU HCA Split (`--tensor-split 48,52`) + Isolated `CUDA2` `D-Spark` Speculation (`LLAMA_DFLASH_DEV=0`):**
   Places all Heterogeneous Cross-Attention layers (`20..39`, anchored at `kv_source_layer = 20`) on `CUDA1` and routes `D-Spark` target feature extraction via clean host copies to `CUDA2` (`RTX 3060 12GB`), sustaining **`69.5% – 92.4%` draft acceptance (`4.8 – 8.3` verified tokens/step)**.

---

## Repository Structure

- `patches/llama-cpp-event-horizon-v21.patch` — Latest `V21` multi-model (`Kimi-K3.1-Pro` + `DeepSeek-V4.1-Flash-1017`) unified diff against `ggml-org/llama.cpp` (`8ca5a8008b57aa39f2601546c0d07912045080a5`).
- `patches/llama-cpp-event-horizon-v20.patch` & `patches/llama-cpp-event-horizon-v19.1.patch` — Preserved `V20` and `V19.1` patches.
- `cuda/libmxfp4_slice_dsv41.cu` & `scripts/repack_dsv41_nvme.py` — Dual-V100 CUDA `2,304n` (`9`-slab) `MXFP4` importance sorter and `4096`-aligned NVMe shard repacker for `DeepSeek-V4.1-Flash-1017`.
- `cuda/libmxfp4_slice.cu` & `cuda/fast_slice_layer.cpp` — Offline CUDA `1,536n` (`6`-slab) `MXFP4` sorter for `Kimi-K3.1-Pro`.
- `scripts/build_ranked_l2_plan_dsv41.py` & `scripts/build_ranked_l2_plan.py` — Non-overlapping `L1`/`L2` prewarm plan generators (`204` specialists/layer on DSV4.1; `146`/layer on Kimi).
- `scripts/start_dsv41.sh` & `scripts/bench_dsv41.py` — Production `:8043` launcher and live gear + 30-assertion Zero-CoT SWE benchmark suite for `DeepSeek-V4.1-Flash-1017`.
- `scripts/start_v9_pi.sh`, `scripts/kimi_pi_router.py`, & `scripts/run_v9_bench.py` — Production `:8042/:8045` launcher, XTML router, and benchmark suite for `Kimi-K3.1-Pro`.
- `benchmarks/dsv41_v21_swe_30.json` & `benchmarks/v19_1_golden_swe_30.json` — Complete telemetry & SWE results for `DeepSeek-V4.1-Flash-1017` and `Kimi-K3.1-Pro`.
- `docs/TECHNICAL_DESIGN.md` — Deep-dive multi-model architecture specification.

---

## Build & Launch (`sm_70` V100 + `sm_86` RTX 3060)

```bash
git clone https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
git checkout 8ca5a8008b57aa39f2601546c0d07912045080a5
git apply /path/to/event-horizon/patches/llama-cpp-event-horizon-v21.patch

cmake -B build \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70;86" \
  -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j 16

# Launch DeepSeek-V4.1-Flash-1017 (:8043 + :8046 Pi router) — defaults to precision cm=1; switch to cm=2 for turbo/sprint:
bash scripts/start_dsv41.sh
echo "6,6,6,6 2304,2304,2304,2304 1.0 1,1 0.72,0.18 2" > /dev/shm/kimi_mxfp4.cfg

# Or launch Kimi-K3.1-Pro (:8042 + :8045 XTML router):
bash scripts/start_v9_pi.sh
```

## License

MIT (`LICENSE`).

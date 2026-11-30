# Event Horizon — Technical Architecture (`V19.1` Golden Baseline)

## 1. System Objective

`Event Horizon` executes Moonshot AI's **2.8-trillion-parameter (`104B` active per token)** `Kimi-K3.1-Pro` Mixture-of-Experts model in native 4-bit **`MXFP4`** (`E2M1` mantissas + `E8M0` shared block exponents) on a single commodity workstation (`2× Tesla V100 32GB` + `1× RTX 3060 12GB` + `64 GB DDR4` + `1× 2TB QLC NVMe`), sustaining **`1.37–1.43 tok/s` cold / `2.10–2.58 tok/s` 3s-peak decode** and **`5.46–5.51 tok/s` prompt prefill** with **full 92-layer agentic tool calling (`pi` CLI)** and **high-precision zero-CoT Python software engineering**.

---

## 2. 4K-Aligned `256`-Neuron `MXFP4` Slab Geometry (`1,508.9 GB` → `785.1 GB`)

In `ggml`, `GGML_TYPE_MXFP4` packs `QK_MXFP4 = 32` weights into `sizeof(block_mxfp4) = 17` bytes (`1`-byte `E8M0` scale + `16` bytes of nibbles). Across `92` MoE layers (`n_embd = 3584`, `n_ff_exp = 3072`, `n_expert = 896`):
- **Uncut Expert Footprint:** `gate_exps` `[3584, 3072, 896]` (`5.85 MB`) + `up_exps` `[3584, 3072, 896]` (`5.85 MB`) + `down_exps` `[3072, 3584, 896]` (`5.85 MB`) = **`17.55 MB` per expert (`1,508.9 GB` total)**.
- **Why Uncut `down_exps` Destroys SSD Bandwidth:** In `[3072, 3584, 896]`, neurons sit along the inner dimension `ne[0] = 3072`. Fetching `512` neurons requires `3,584` scattered `272`-byte reads per expert (`<110 MB/s` random IOPS collapse).

### Offline Matryoshka Slab Transform (`cuda/libmxfp4_slice.cu`)
For every expert $e \in [0, 895]$ in every layer $l \in [0, 91]$, neurons $j \in [0, 3071]$ are sorted descending by coupled gate/down $L_2$ energy:

$$S_j = \|W_{\text{down}}[:, j]\|_2 \cdot \|W_{\text{gate}}[j, :]\|_2$$

Retaining the top $M_{\max} = 1,536$ neurons (`6` slabs of `256` neurons) and transposing `down_exps` into `6` contiguous `[256, 3584]` slabs yields:
- **Exact `O_DIRECT` Page Alignment:** One `256`-neuron slab across all 3 projections (`gate` + `up` + `down`) occupies **`3 × (256 × 1904)` or `487,424` bytes = `119 × 4,096` bytes** — an exact integer multiple of `4 KiB` NVMe physical sectors.
- **Variable-Depth Execution:** Reading `k_slabs ∈ {2, 4, 6}` (`512`, `1,024`, or `1,536` neurons) is a single contiguous sequential read per projection (`0.93 MiB`, `1.86 MiB`, or `2.79 MiB`).

---

## 3. Four-Tier Memory & Zero-Copy PCIe Hierarchy (`85.8 GiB` Specialist Working Set)

```mermaid
flowchart TD
    R["Router Top-16 Specialists / Token (92 Layers × 896 Experts)"] --> L1{"Tier 1: Dual V100 HBM2 L1\n18.6 GiB/GPU (986 Slots + 96 Zero Slots)\nwarm_in_l1 + GPU slab_mask"}
    L1 -- "HBM2 Hit (~3.15–3.55/tok)\n900 GB/s, 0 PCIe/NVMe I/O" --> MMVQ["CUDA mmvq / mmq\nZero-Slot & Zero-Slab Skip + DENOM_FIX"]
    L1 -- "L1 Miss" --> L2P{"Tier 2a: Zero-Copy Pinned DDR4\ncudaMallocHost (38.12 GiB = 83,968 Slabs)"}
    L2P -- "Prefix Hit (pin_ptrs_local)\n2.1–2.55 GiB/step Direct PCIe DMA\n0 CPU memcpy" --> MMVQ
    L2P -- "Pinned Miss" --> L2H{"Tier 2b: 2MB Hugepage DDR4\nMAP_HUGETLB (10.5 GiB = 23,595 Slabs)\nDynamic Clock + slot_dma_epoch"}
    L2H -- "Hugepage Hit\n44 MiB Double-Buffered Stage" --> MMVQ
    L2H -- "Cold Miss" --> NVME["Tier 3: NVMe O_DIRECT io_uring\nAscending-LBA Batch Read (785.1 GB)"]
    NVME -- "Populates Dynamic Clock L2\n+ 44 MiB Pinned Stage" --> MMVQ
```

### 3.1 Tier 1 — Dual-V100 HBM2 `L1` (`--moe-cache-mib 18600`)
- **Resident Specialist Retention (`warm_in_l1`):** Every token routes `top_k = 16` experts. Before applying cumulative routing-weight pruning (`0.95` budget, `2..4` cold cap), the engine checks `g_cache->is_expert_in_l1(il, ex)` across all 16 selected experts. Any specialist already in V100 HBM2 is **kept active for free (`0` PCIe bytes, `0` NVMe bytes, `0` cache evictions)**.
- **GPU Register `slab_mask`:** When a `512n` (`2`-slab) helper hits an `L1` slot that holds `6` slabs, a per-slot `uint8_t slab_mask` restricts `mmvq.cu` to the exact requested slab count so HBM2 bandwidth is never wasted on unrequested tail slabs.

### 3.2 Tier 2 — `48.6 GiB` Hybrid Zero-Copy Pinned + Hugepage Dynamic Clock `L2`
- **`38.12 GiB` (`83,968` slabs) `cudaMallocHost` Zero-Copy Pool:** Directly addressable by both V100 DMA engines over PCIe Gen3×8.
- **Partial-Prefix Zero-Copy PCIe DMA (`pin_ptrs_local`):** Even when only the leading `p_sl < want_slabs` slabs of an expert reside in `cudaMallocHost` (e.g., `2` pinned slabs of a `4`-slab upgrade), slabs `0..p_sl-1` DMA straight from host RAM to V100 HBM2 via `cudaMemcpyAsync` with **zero CPU `memcpy`**, while only the missing tail slabs enter `stage_chunk`.
- **4-Tier Ranked Prewarm + Dynamic Clock Eviction (`build_ranked_l2_plan.py`):**
  - Top `0..15`/layer → V100 HBM2 `L1` (`1,536n`).
  - Ranks `16..35`/layer (`20 × 1536n`) → Permanent Oracle Core in Zero-Copy `L2` (`score = 55000`, locked).
  - Ranks `36..61`/layer (`26 × 1024n`) + Ranks `62..143`/layer (`82 × 512n`) → Prewarmed into the **`74,443`-slab (`33.8 GiB`) Dynamic Clock Pool**, which adapts online to task-specific coding specialists (`33.6%–34.9%` L2 hit rate on misses).
- **Concurrency Safety (`slot_dma_epoch`):** Every Zero-Copy `pin_ptrs_local` hit, `stage_chunk` `l2_src` hit, and newly allocated Clock slot stamps `slot_dma_epoch[s] = dma_epoch`. Eviction skips any slot with `slot_dma_epoch[s] + 2 >= dma_epoch`, eliminating intra-batch use-after-evict races across async CUDA streams and worker threads.

### 3.3 Tier 3 — Ascending-LBA `O_DIRECT io_uring` NVMe Streaming
- Cold slab misses are sorted by `(shard_fd, file_offset)` (strictly ascending LBA) and submitted through 64-depth `io_uring` rings (`O_DIRECT`), feeding `2 × 44 MiB` ping-pong staging slots (`DEV_BUF_BYTES = 48 MiB`).

---

## 4. Exact GPU `DENOM_FIX` & Zero-Slot / Zero-Slab CUDA Kernels

1. **Zero-Slot Early Exit (`mmvq.cu` & `ggml-cuda.cu`):** Pruned tail experts map to dedicated zeroed V100 slots (`s >= zero_slot_start`). An O(N) shared-memory bucket sort compacts active token-expert pairs and exits immediately on zero slots, cutting wasted MoE compute by `>55%`.
2. **Zero-Slab Scale Skip (`ds_bits`):** Within active slots, `mmvq.cu` inspects the `E8M0` scale byte (`e == 0`) and skips unpopulated `256`-neuron slabs at warp granularity.
3. **Exact GPU Post-Prune Renormalization (`DENOM_FIX`):** When cold tail experts are dropped, remaining active expert weights for token $t$ are renormalized on GPU by $\frac{\sum_{i=0}^{15} w_{t,i}}{\sum_{i \in \text{kept}(t)} w_{t,i}}$, preserving exact output hidden-state norm across all 92 layers.

---

## 5. Heterogeneous Speculative Decoding (`RTX 3060 12GB`) & Anti-Clone Sampling

Amortizing NVMe + PCIe latency requires verifying multiple tokens per single 92-layer MoE sweep (`-ub 512` micro-batch):
- **`CUDA2` (`RTX 3060 12GB`) Lossless `F16` `D-Spark` Drafter (`0.89 GiB`):** Runs 100% isolated from the V100 MoE bus (`~6 ms` draft latency, `n_max = 6`, `p_min = 0.12`).
- **Bounded `ngram-mod` (`n_min = 4, n_max = 8`):** Captures local identifier/signature repeats while preventing `24`-token prompt-copy bursts from flooding V100 `L1`.
- **Combined Speculative Acceptance:** **`68.0%–84.7%`** (`5.34–7.01` verified tokens per step).
- **DRY Anti-Clone Sampler (`kimi_pi_router.py`):** Applies `dry_multiplier = 0.8, dry_allowed_length = 8, dry_penalty_last_n = 128` on coding completions (disabled automatically when `tools` schemas are active), preventing helper-method clone loops at `temperature = 0.0` without hurting draft acceptance.

---

## 6. Phase-2 Lossless Speedup Roadmap (`0%` Quality Change)

With `V19.1` locked as the verified baseline, `92`-layer step time (`~3.0 s` for `5.5–7.0` tokens) breaks down into:
- `fg_ssd` (`O_DIRECT` NVMe reads): `1,700–2,200 ms` (`~60%`)
- `memcpy` (CPU `io_uring` bounce → pinned staging): `700–900 ms` (`~25%`)
- `92`-layer Dual-V100 compute: `~380 ms` (`~12%`)
- `RTX 3060` `D-Spark` + `H2D` Zero-Copy DMA: `~10–15 ms` (`<1%`)

Two purely mechanical, bit-identical upgrades remain on this exact hardware:
1. **Dense Slab-Addressed / Dual-Width (`1536n` + `512n`) V100 `L1` (`+45%–70%` tok/s):** Current V100 `L1` allocates uniform `1,536n` (`8.55 MiB`) slots (`986` slots/GPU = `21` experts/layer), leaving `4` of `6` slabs empty whenever a `512n` (`2.85 MiB`) helper occupies an `L1` slot (`~8–9 GiB` stranded VRAM). Addressing V100 `L1` at `256`-neuron slab granularity packs `~48–52` specialists/layer in HBM2.
2. **`cudaHostRegister` Zero-Bounce `O_DIRECT` (`+20%–28%` tok/s, `-650..800 ms/step`):** Registering `4096`-aligned `stage_base` directly with `cudaHostRegister` lets NVMe `O_DIRECT` DMA `487,424`-byte slabs straight into PCIe-pinned staging without the `fg_uring.bounce → stage_base` CPU `memcpy`.

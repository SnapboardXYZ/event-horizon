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

## 6. `V20` Implemented Upgrades (`patches/llama-cpp-event-horizon-v20.patch`)

`V20` implements both mechanical bandwidth reductions on top of the `V19.1` baseline without altering active expert selection or `MXFP4` weights:

1. **`512`-Neuron (`2`-Slab) Block-Addressed V100 `L1` (`KIMI_BLOCK512_L1=1`):**
   - Splits `moe_cache` HBM2 banks into `512`-neuron (`2`-slab = `974,848`-byte/projection) virtual blocks (`ve = b * 896 + e`, `[3, 896]` `GGML_TYPE_I32` `slot_map`, transposed on GPU into `[n_expert_used, n_tokens, 3]`).
   - Enforces `pinned_l1` in `moe_cache_lru::candidate()` so Top-`16` `1,536n` specialists per layer stay permanently locked in V100 HBM2 across prompt-prefill bursts, seeds `22` extra `512n` helpers per layer (`6,440` HBM2 blocks = `38` specialists/layer), and skips inactive `b = 1, 2` blocks across `up`, `gate`, and `down`.
2. **True Exclusive `L1`/`L2` Partitioning + `100%` Zero-Copy Pinned `L2` + 2-Hit Doorkeeper:**
   - Removes all `12.31 GiB` (`26,496` slabs) of duplicate Top-`16` specialists from host `L2`, shifting `L2` exclusively to ranks `16..145`.
   - Allocates the entire `42.0–45.6 GiB` `L2` pool via `cudaMallocHost` (`0` unpinned `mmap` slabs) with per-slab direct `cudaMemcpyAsync` (`3.8–6.2 GiB/step` `pin_dma`) and a 2-hit TinyLFU doorkeeper (`ex_freq >= 2`) so one-off cold NVMe misses never evict pre-warmed Oracle `L2` slots.
3. **Zero-Bounce `io_uring` `O_DIRECT` Into Pinned Staging (`dst_override`):**
   - DMAs `4096`-aligned `O_DIRECT` NVMe reads straight from SSD into `cudaMallocHost` `stage_base` (`actual_src = dst_override + (foff & 4095)`), cutting CPU `memcpy` from `700–900 ms/step` down to `98–218 ms/step` (`16–40 ms/tok`, `-75%..-88%`) and lifting `:8045` sustained decode up to `2.10 tok/s` (`3.22 tok/s` 3s-peak) and prompt prefill up to `6.36 tok/s`.
4. **Phase-Aware Sampler (`REASONING_BUDGET_DONE` in `common/sampling.cpp`) & `--cache-ram` Multi-Branch Prefix Cache:**
   - Switches to `chain_post` (`DRY = 0.0`) strictly on `REASONING_BUDGET_DONE` so multi-turn XTML `edit` tool calls (`Gate 1`) preserve exact `oldText`/`newText` identifiers while zero-CoT coding (`REASONING_BUDGET_IDLE`) retains `dry_allowed_length = 8` anti-clone protection.
   - Enables `--cache-ram` multi-branch KV caching (`5.4×` faster divergent branch resume: `119.72 s -> 22.06 s` TTFT).

#!/usr/bin/env python3
"""Generate Event Horizon V21 non-overlapping L1/L2 pre-warm plan for DeepSeek-V4.1-Flash-1017.

Reads an empirical 40x384 uint32 router activation frequency profile (or uniform fallback)
and emits a 40-line `ranked_l2_plan.txt` covering 204-224 specialists/layer across:
  - V100 HBM2 L1: Top-32 full 2304n (3 blocks, pinned) + Ranks 32..95 core 768n (blk 0, pinned)
                  + optional tail 768n helpers (blk 0, unpinned)
  - Zero-Copy Pinned DDR4 L2: Ranks 32..55 slabs 3..8 (6 slabs, zero overlap with L1 blk 0!),
                              Ranks 56..95 slabs 3..5 (3 slabs, zero overlap with L1 blk 0!),
                              Ranks 96..183 slabs 0..2 (3 slabs = 768n).
"""
import argparse
import struct
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", type=Path, required=True, help="Path to 40x384 uint32 router hit profile (.bin)")
    ap.add_argument("--output", type=Path, default=Path("ranked_l2_plan.txt"))
    ap.add_argument("--n-hbm", type=int, default=32, help="Full 2304n (3-block) experts pinned in HBM2 L1")
    ap.add_argument("--n-l9", type=int, default=24, help="2304n experts split across HBM2 blk0 + Pinned L2 slabs 3..8")
    ap.add_argument("--n-l6", type=int, default=40, help="1536n experts split across HBM2 blk0 + Pinned L2 slabs 3..5")
    ap.add_argument("--n-l3", type=int, default=88, help="768n experts in Pinned L2 slabs 0..2")
    ap.add_argument("--n-tail", type=int, default=40, help="Additional unpinned 768n blk0 experts in HBM2 L1")
    args = ap.parse_args()

    raw = args.profile.read_bytes()
    n_u32 = len(raw) // 4
    assert n_u32 >= 40 * 384, f"Profile too small: {n_u32} uint32s < 15360"
    vals = struct.unpack(f"<{40 * 384}I", raw[: 40 * 384 * 4])

    n_tot = args.n_hbm + args.n_l9 + args.n_l6 + args.n_l3 + args.n_tail
    with args.output.open("w", encoding="utf-8") as out:
        for il in range(40):
            row = vals[il * 384 : (il + 1) * 384]
            ordered = sorted(range(384), key=lambda e: (-row[e], e))
            eids = " ".join(str(e) for e in ordered[:n_tot])
            out.write(f"{il} {args.n_hbm} {args.n_l9} {args.n_l6} {args.n_l3} {eids}\n")

    print(f"Wrote {args.output} ({n_tot} non-overlapping specialists/layer across 40 layers).")


if __name__ == "__main__":
    main()

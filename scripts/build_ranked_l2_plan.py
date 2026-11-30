import json, struct
from collections import Counter

manifest = json.load(open("/mnt/nvme/kimi31/matryoshka-a/manifest.json"))
hot_map = manifest["hot_map"]

freq = {il: Counter() for il in range(1, 93)}
mct_path = "/mnt/data/kimi31-klx-iq1s/teacher-latent/all-resident-trial-HOybHcOt/ranked/prefill-routes.mct"

try:
    data = open(mct_path, "rb").read()
    pos = 0
    magic = data[pos:pos+4]; pos += 4
    if magic == b"MCT1":
        n_layer, n_exp_used, n_group = struct.unpack_from("<III", data, pos); pos += 12
        for _ in range(n_group):
            dev, n_exp, n_l = struct.unpack_from("<III", data, pos); pos += 12
            pos += 4 * n_l
            pos += 16 + 24
            n_ten, = struct.unpack_from("<I", data, pos); pos += 4
            pos += 8 * n_ten
        while pos + 12 <= len(data):
            il, n_used, n_ids = struct.unpack_from("<iii", data, pos); pos += 12
            if pos + 4 * n_ids > len(data):
                break
            ids = struct.unpack_from(f"<{n_ids}i", data, pos); pos += 4 * n_ids
            if 1 <= il <= 92 and n_used > 0:
                for idx, e in enumerate(ids):
                    if 0 <= e < 896:
                        rank = idx % n_used
                        w = 5 if rank == 0 else (2 if rank < 4 else 1)
                        freq[il][e] += w
except Exception as ex:
    print("MCT parse note:", ex)

out_path = "/mnt/nvme/kimi31/matryoshka-a/ranked_l2_plan.txt"
# V13.1 Lossless 1536/1024/512 Tier-Aligned Hierarchy + 38.12 GiB Zero-Copy Pinned DDR4 L2:
# - Ranks 0..15  (16/layer, 1536n): Seeded into V100 HBM2 L1 at boot (0 extra SSD reads) + backed in Zero-Copy Pinned DDR4!
# - Ranks 0..31  (32/layer, 1536n): Zero-Copy Pinned DDR4 1536n (32*6*3*92 = 52,992 slabs)
# - Ranks 32..67 (36/layer, 1024n): Zero-Copy Pinned + Hugepage 1024n (36*4*3*92 = 39,744 slabs -> 83,968 pinned!)
# - Ranks 68..93 (26/layer,  512n): Hugepage DDR4 512n (26*2*3*92 = 14,352 slabs -> 107,088 / 107,563!)
N_HBM_TOT  = 16
N_L2_6     = 20   # Ranks 0..19 at 6 slabs (1536n, 33,120 Zero-Copy Pinned slabs!)
N_L2_3     = 26   # Ranks 20..45 at 4 slabs (1024n, 28,704 Zero-Copy Pinned slabs!)
N_L2_2     = 82   # Ranks 46..127 at 2 slabs (512n, 45,264 slabs -> 83,904 Pinned + 23,184 Hugepage = 107,088!)
N_TOT      = N_L2_6 + N_L2_3 + N_L2_2  # 128 gap-free 1536/1024/512 specialists/layer!

with open(out_path, "w") as out:
    for il in range(1, 93):
        hot36 = [int(x) for x in hot_map.get(str(il), []) if 0 <= int(x) < 896]
        hot36_sorted = sorted(hot36, key=lambda e: (-freq[il][e], e))
        hot_set = set(hot36_sorted)
        rest_ranked = [e for e, _ in freq[il].most_common(896) if e not in hot_set]
        seen = set(hot36_sorted) | set(rest_ranked)
        tail = [e for e in range(896) if e not in seen]
        ordered = hot36_sorted + rest_ranked + tail
        assert len(ordered) == 896
        out.write(f"{il} {N_HBM_TOT} {N_L2_6} {N_L2_3} {N_L2_2} " + " ".join(str(e) for e in ordered[:N_TOT]) + "\n")

print(f"Wrote {out_path}: {N_HBM_TOT} HBM2 + ({N_L2_6}x1536n + {N_L2_3}x768n + {N_L2_2}x512n) Wide L2 = {N_TOT} specialists/layer!")

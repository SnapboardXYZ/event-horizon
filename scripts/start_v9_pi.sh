#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH=/mnt/data/kimi31-klx-iq1s/engine-sm70-sm86/bin:/mnt/nvme/kimi31/bin
export KIMI_SLOT_M="${KIMI_SLOT_M:-1536}"
export KIMI_BLOCK512_L1="${KIMI_BLOCK512_L1:-1}"
export KIMI_L2_MIB="${KIMI_L2_MIB:-42000}"
export KIMI_PINNED_MIB="${KIMI_PINNED_MIB:-42500}"
export KIMI_PHASE_SAMPLER="${KIMI_PHASE_SAMPLER:-1}"
export KIMI_THINK_DRAFT_MAX="${KIMI_THINK_DRAFT_MAX:-4}"
export KIMI_PREWARM_L2="${KIMI_PREWARM_L2:-1}"
export KIMI_L2_PLAN="${KIMI_L2_PLAN:-/mnt/nvme/kimi31/matryoshka-a/ranked_l2_plan.txt}"
export KIMI_IP_BOOKS="16,16,16,16"
export KIMI_M_NEURONS="${KIMI_SLOT_M},${KIMI_SLOT_M},${KIMI_SLOT_M},${KIMI_SLOT_M}"

MOE_VRAM_MIB="${KIMI_MOE_VRAM_MIB:-18600}"
CTX_SIZE="${KIMI_CTX:-32768}"
KV_TYPE="${KIMI_KV_TYPE:-f16}"
CACHE_RAM_MIB="${KIMI_CACHE_RAM_MIB:-2048}"

CFG_TMP="/dev/shm/.kimi_mxfp4.cfg.$$.tmp"
echo "16,16,16,16 ${KIMI_M_NEURONS} 0.95 2,4 0.40,0.56" > "${CFG_TMP}"
mv -f "${CFG_TMP}" /dev/shm/kimi_mxfp4.cfg

fuser -k 8045/tcp >/dev/null 2>&1 || true
fuser -k 8042/tcp >/dev/null 2>&1 || true
sleep 1.5

nohup /mnt/data/kimi31-klx-iq1s/engine-sm70-sm86/bin/llama-server \
  -m /mnt/nvme/kimi31-mxfp4/MXFP4_MOE/moonshotai.Kimi-K3.1-Pro-MXFP4_MOE-00001-of-00033.gguf \
  -a kimi-k3.1-pro-v9 \
  --host 127.0.0.1 --port 8042 \
  --device CUDA0,CUDA1 --split-mode layer --tensor-split 51,49 \
  -ot '\.ffn_(up|down|gate)_exps\.weight$=CPU,^token_embd\.weight$=CPU' \
  --moe-cache-mib "${MOE_VRAM_MIB}" --moe-cache-cpu-share 0.0 \
  --no-op-offload -ngl all --fit off --load-mode mmap --no-repack --no-warmup \
  --offline --no-webui --perf --reasoning-format deepseek --no-reasoning-preserve \
  -np 1 -c "${CTX_SIZE}" -ctk "${KV_TYPE}" -ctv "${KV_TYPE}" --cache-ram "${CACHE_RAM_MIB}" \
  -fa on -t 6 -b 2048 -ub 512 \
  --spec-type ngram-mod,draft-dspark \
  --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 8 \
  --spec-draft-model /mnt/nvme/kimi31/matryoshka-a/dspark-f16.gguf \
  --spec-draft-device CUDA2 --spec-draft-ngl 999 \
  --spec-draft-n-max 6 --spec-draft-p-min 0.12 \
  </dev/null >/mnt/nvme/kimi31/logs/kimi_v9_server.log 2>&1 &
SRV_PID=$!

nohup python3 -u /mnt/nvme/kimi31/bin/kimi_pi_router.py \
  </dev/null >/mnt/nvme/kimi31/logs/kimi_pi_router.log 2>&1 &
RTR_PID=$!

echo "STARTED V20 SRV_PID=$SRV_PID RTR_PID=$RTR_PID (VRAM=${MOE_VRAM_MIB}MiB L2=${KIMI_L2_MIB}MiB PIN=${KIMI_PINNED_MIB}MiB KV=${KV_TYPE} CTX=${CTX_SIZE})"

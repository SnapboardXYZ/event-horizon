#!/usr/bin/env bash
set -euo pipefail

BIN="${DSV41_BIN:-/mnt/nvme/dsv41-mxfp4/build-sm70-sm86/bin/llama-server}"
export LD_LIBRARY_PATH="$(dirname "${BIN}"):${LD_LIBRARY_PATH:-}"

export KIMI_SLOT_M="${KIMI_SLOT_M:-2304}"
export KIMI_BLOCK512_L1="${KIMI_BLOCK512_L1:-1}"
export KIMI_L2_MIB="${KIMI_L2_MIB:-42000}"
export KIMI_PINNED_MIB="${KIMI_PINNED_MIB:-42500}"
export EH_HBM_PIN_1BLK="${EH_HBM_PIN_1BLK:-64}"
export EH_HBM_EXTRA_1BLK="${EH_HBM_EXTRA_1BLK:-64}"
export EH_HBM_TAIL_1BLK="${EH_HBM_TAIL_1BLK:-20}"
export EH_SKIP_COLD_TAIL_RANK="${EH_SKIP_COLD_TAIL_RANK:-0}"
export KIMI_PREWARM_L2="${KIMI_PREWARM_L2:-1}"
export KIMI_L2_PLAN="${KIMI_L2_PLAN:-/mnt/nvme/dsv41-mxfp4/ranked_l2_plan.txt}"
export KIMI_IP_BOOKS="${KIMI_IP_BOOKS:-6,6,6,6}"
export KIMI_M_NEURONS="${KIMI_M_NEURONS:-${KIMI_SLOT_M},${KIMI_SLOT_M},${KIMI_SLOT_M},${KIMI_SLOT_M}}"
export KIMI_PHASE_SAMPLER="${KIMI_PHASE_SAMPLER:-0}"
export LLAMA_DFLASH_DEV="${LLAMA_DFLASH_DEV:-0}"

MOE_VRAM_MIB="${DSV41_MOE_VRAM_MIB:-49000}"
CTX_SIZE="${DSV41_CTX:-65536}"
KV_TYPE="${DSV41_KV_TYPE:-f16}"
CACHE_RAM_MIB="${DSV41_CACHE_RAM_MIB:-2048}"
PORT="${DSV41_PORT:-8043}"
ROUTER_PORT="${DSV41_ROUTER_PORT:-8046}"
TENSOR_SPLIT="${DSV41_TENSOR_SPLIT:-48,52}"
DRAFT_N_MAX="${DSV41_DRAFT_N_MAX:-5}"
DRAFT_P_MIN="${DSV41_DRAFT_P_MIN:-0.05}"
NGRAM_MAX="${DSV41_NGRAM_MAX:-8}"
REASONING_BUDGET="${DSV41_REASONING_BUDGET:-3072}"
SPEC_TYPE="${DSV41_SPEC_TYPE:-draft-dspark}"
CFG_LINE="${DSV41_CFG_LINE:-6,6,6,6 ${KIMI_M_NEURONS} -0.95 1,1 0.72,0.18 2}"

CFG_TMP="/dev/shm/.kimi_mxfp4.cfg.$$.tmp"
echo "${CFG_LINE}" > "${CFG_TMP}"
mv -f "${CFG_TMP}" /dev/shm/kimi_mxfp4.cfg

fuser -k "${ROUTER_PORT}/tcp" >/dev/null 2>&1 || true
fuser -k "${PORT}/tcp" >/dev/null 2>&1 || true
for _ in $(seq 1 30); do
  USED0="$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 0)"
  [ "${USED0:-0}" -lt 1000 ] && break
  sleep 0.5
done
sleep 0.5

nohup "${BIN}" \
  -m /mnt/nvme/dsv41-mxfp4/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf \
  -a deepseek-v4.1-flash-1017-eh \
  --host 127.0.0.1 --port "${PORT}" \
  --device CUDA0,CUDA1 --split-mode layer --tensor-split "${TENSOR_SPLIT}" \
  -ot '\.ffn_(up|down|gate)_exps\.weight$=CPU,^token_embd\.weight$=CPU,^per_layer_token_embd\.weight$=CPU' \
  --moe-cache-mib "${MOE_VRAM_MIB}" --moe-cache-cpu-share 0.0 \
  --no-op-offload -ngl all --fit off --load-mode mmap --no-repack --no-warmup \
  --offline --no-webui --perf --reasoning-format deepseek --no-reasoning-preserve \
  --reasoning-budget "${REASONING_BUDGET}" \
  --reasoning-budget-message $'\nOkay, I have enough context—executing now.' \
  -np 1 -c "${CTX_SIZE}" -ctk "${KV_TYPE}" -ctv "${KV_TYPE}" --cache-ram "${CACHE_RAM_MIB}" \
  -fa on -t 6 -b 2048 -ub 512 \
  --spec-type "${SPEC_TYPE}" \
  --spec-ngram-mod-n-match 16 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max "${NGRAM_MAX}" \
  --spec-draft-model /mnt/nvme/dsv41-mxfp4/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
  --spec-draft-device CUDA2 --spec-draft-ngl 999 \
  --spec-draft-n-max "${DRAFT_N_MAX}" --spec-draft-p-min "${DRAFT_P_MIN}" \
  </dev/null >/mnt/nvme/dsv41-mxfp4/logs/dsv41_server.log 2>&1 &
SRV_PID=$!

nohup python3 -u /mnt/nvme/dsv41-mxfp4/dsv41_pi_router.py \
  </dev/null >/mnt/nvme/dsv41-mxfp4/logs/dsv41_pi_router.log 2>&1 &
RTR_PID=$!

echo "STARTED DSV41 V21 SRV_PID=$SRV_PID RTR_PID=$RTR_PID PORT=$PORT ROUTER=$ROUTER_PORT (CTX=${CTX_SIZE} VRAM=${MOE_VRAM_MIB}MiB L2=${KIMI_L2_MIB}MiB PIN=${KIMI_PINNED_MIB}MiB SPLIT=${TENSOR_SPLIT})"

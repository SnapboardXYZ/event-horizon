#!/usr/bin/env bash
set -euo pipefail
export LD_LIBRARY_PATH=/mnt/data/kimi31-klx-iq1s/engine-sm70-sm86/bin:/mnt/nvme/kimi31/bin
export KIMI_SLOT_M=1536
export KIMI_L2_MIB=50000
export KIMI_PREWARM_L2=1
export KIMI_L2_PLAN=/mnt/nvme/kimi31/matryoshka-a/ranked_l2_plan.txt
export KIMI_IP_BOOKS="16,16,16,16"
export KIMI_M_NEURONS="1536,1536,1536,1536"

echo "16,16,16,16 1536,1536,1536,1536 0.95 2,4 0.40,0.56" > /dev/shm/kimi_mxfp4.cfg

fuser -k 8045/tcp >/dev/null 2>&1 || true
fuser -k 8042/tcp >/dev/null 2>&1 || true
sleep 1.5

nohup /mnt/data/kimi31-klx-iq1s/engine-sm70-sm86/bin/llama-server \
  -m /mnt/nvme/kimi31-mxfp4/MXFP4_MOE/moonshotai.Kimi-K3.1-Pro-MXFP4_MOE-00001-of-00033.gguf \
  -a kimi-k3.1-pro-v9 \
  --host 127.0.0.1 --port 8042 \
  --device CUDA0,CUDA1 --split-mode layer --tensor-split 51,49 \
  -ot '\.ffn_(up|down|gate)_exps\.weight$=CPU,^token_embd\.weight$=CPU' \
  --moe-cache-mib 18600 --moe-cache-cpu-share 0.0 \
  --no-op-offload -ngl all --fit off --load-mode mmap --no-repack --no-warmup \
  --offline --no-webui --perf --reasoning-format deepseek \
  -np 1 -c 32768 --cache-ram 0 \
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

echo "STARTED V9 SRV_PID=$SRV_PID RTR_PID=$RTR_PID"

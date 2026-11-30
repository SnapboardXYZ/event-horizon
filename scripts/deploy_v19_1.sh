#!/usr/bin/env bash
set -euo pipefail

pkill -f '[r]un_v9_bench.py' || true
fuser -k 8045/tcp >/dev/null 2>&1 || true
fuser -k 8042/tcp >/dev/null 2>&1 || true
sleep 1.5

echo "[1/3] Generating V10.1 Exclusive 4-Tier Plan (16 HBM2 + 95 Exclusive L2 = 107 unique specialists/layer)..."
python3 /tmp/build_ranked_l2_plan.py

echo "[2/3] Compiling V10.1 llama-server..."
cmake --build /mnt/data/kimi31-klx-iq1s/engine-sm70-sm86 --target llama-server -j 8

echo "[3/3] Booting 92-layer V10.1 server (:8042) + Pi Router (:8045)..."
bash /mnt/nvme/kimi31/bin/start_v9_pi.sh

T0=$(date +%s)
for i in $(seq 1 240); do
  if curl -sf http://127.0.0.1:8042/health | grep -q ok; then
    T1=$(date +%s)
    echo "V10.1 SERVER READY in $((T1 - T0))s!"
    grep -E 'kimi-v10|kimi-mxfp4|MoE cache size|dspark' /mnt/nvme/kimi31/logs/kimi_v9_server.log | tail -n 15 || true
    break
  fi
  sleep 1
done

curl -sf http://127.0.0.1:8042/health | grep -q ok
nohup python3 -u /mnt/nvme/kimi31/bin/run_v9_bench.py </dev/null >/mnt/nvme/kimi31/logs/v9_bench.log 2>&1 &
echo "LAUNCHED V10.1 BENCHMARK PID=$!"

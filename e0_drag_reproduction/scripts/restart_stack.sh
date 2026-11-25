#!/bin/bash
# Clean restart of the whole stack: chain (scores back to 10.0), six data sources, LLM service.
# Usage: bash restart_stack.sh [seed]      (default seed 42; use 43 and 44 for the repeats)
REPO=/kaggle/working/Reliable-dRAG
PY=/kaggle/working/venv/bin/python
SEED=${1:-42}
export MPLBACKEND=Agg
filter() { grep -v -i "sitecustomize\|wrapt"; }
echo "[1/6] stopping old processes"
pkill -f "hardhat node" 2>/dev/null; pkill -f "app/server.py" 2>/dev/null; pkill -f "EngineCore" 2>/dev/null
sleep 8
echo "[2/6] fresh chain"
rm -rf $REPO/drag_contract/ignition/deployments/chain-31337
cd $REPO/drag_contract
setsid nohup npx hardhat node --hostname 127.0.0.1 > ../hardhat.log 2>&1 &
sleep 15
npm run deploy:local 2>&1 | grep -E "DragScores|successfully" | head -3
cd $REPO
echo "[3/6] source configs and registration (scores 10.0)"
$PY make_source_configs.py $REPO 2>&1 | filter | tail -1
$PY register_sources.py $REPO 2>&1 | filter | tail -1 | cut -c1-200
echo "[4/6] data sources"
cd $REPO/drag_data_source
for p in 0 20 40 60 80 100; do
  CONFIG_PATH=configs/native_sources_$p.yaml setsid nohup $PY app/server.py > ../src_$p.log 2>&1 &
done
echo "[5/6] LLM service (seed $SEED)"
cd $REPO/drag_llm_service
FLASK_DEBUG=false DRAG_SEED=$SEED VLLM_USE_FLASHINFER_SAMPLER=0 setsid nohup $PY app/server.py > ../llm.log 2>&1 &
echo "[6/6] waiting for all services (up to 8 min)"
for i in $(seq 1 96); do
  ok=0; for port in 8001 8002 8003 8004 8005 8006; do curl -s -m 2 http://127.0.0.1:$port/health >/dev/null 2>&1 && ok=$((ok+1)); done
  llm=$(curl -s -m 2 http://127.0.0.1:9000/health 2>/dev/null)
  [ "$ok" = "6" ] && [ -n "$llm" ] && break
  sleep 5
done
echo "sources answering: $ok/6 | llm: ${llm:-NOT UP}"
curl -s -m 30 http://127.0.0.1:9000/health/data_sources | $PY -c "import sys,json; d=json.load(sys.stdin); print('data sources via LLM service:', {k:v['status'] for k,v in d['data_sources'].items()})" 2>&1 | filter
echo "chain scores:"; cd $REPO; $PY - <<'PYEOF' 2>&1 | filter
import sys
sys.path.insert(0, "drag_python_client")
from drag_python_client import DragScoresClient
c = DragScoresClient(project_root=".", provider_url="http://127.0.0.1:8545")
print(c.get_scores_batch([f"sources_{p}" for p in (0,20,40,60,80,100)]))
PYEOF
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

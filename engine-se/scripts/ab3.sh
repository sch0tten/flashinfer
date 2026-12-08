#!/bin/bash
# ab3.sh <gpu index> <pci bus id> <port> <tag>: interleaved engine starts, stock flashinfer_b12x (S, stock venv) against the
# small-M FP4 tile patch (P, venv vllm-b12x-fp4small, no switches). Dense QAD checkpoint. No host setting is changed.
GI=$1; BUS=$2; PORT=$3; TAG=$4
Q=$HOME/llms/qwen4; D=$Q/bench/pr/engine-$TAG; mkdir -p $D/logs $D/raw; cd $D
say(){ echo "$(date -u +%FT%TZ) $*" | tee -a $D/logs/ab.log; }
free_ok(){ u=$(nvidia-smi -i $BUS --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 100 ]; }
i=0
for A in ${ORDER:-S P P S S P P S}; do
  i=$((i+1)); L=pr-$TAG-$i-$A; VV=$Q/venvs/vllm; XE=
  [ -e $Q/bench/SE.lock ] && { say "SE.lock present: abort"; exit 3; }
  XA=
  case $A in P|P0|PF) VV=$Q/venvs/vllm-b12x-fp4small
    XE="FLASHINFER_WORKSPACE_BASE=$VV/flashinfer-workspace B12X_COMPILE_CACHE_DIR=$VV/b12x-cache";; esac
  # F: stock venv with a fresh tuner cache. S0/P0: tuner off (default plan only).
  case $A in F) mkdir -p $D/fresh-tune; XE="FLASHINFER_AUTOTUNE_CACHE_DIR=$D/fresh-tune";; S0|P0) XA=--disable-flashinfer-autotune;;
    SF|PF) mkdir -p $D/tune-$i; XE="$XE FLASHINFER_AUTOTUNE_CACHE_DIR=$D/tune-$i";; esac   # SF/PF: own empty tuner cache for every start
  free_ok || { say "GPU $GI not empty: abort"; exit 3; }
  ss -ltnH "sport = :$PORT" | grep -q . && { say "port $PORT busy: abort"; exit 3; }
  say "START $L (venv $(basename $VV); env $XE; power limit $(nvidia-smi -i $BUS --query-gpu=power.limit --format=csv,noheader))"
  echo "$(date -u +%FT%TZ) START qwen4-bench $L (GPU $GI bus $BUS only) on 127.0.0.1:$PORT" >> $HOME/llms/service-log.txt
  env $XE CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GI VLLM_USE_RUST_FRONTEND=1 MAX_JOBS=4 FLASHINFER_JIT_PREBUILD_MAX_JOBS=4 \
  VLLM_ENGINE_READY_TIMEOUT_S=3600 setsid $VV/bin/vllm serve $Q/models/q38-27b-nvfp4-nvqad --quantization modelopt --reasoning-parser qwen3 \
    --kernel-config '{"linear_backend_per_quant":{"nvfp4_w4a4":"flashinfer_b12x"}}' \
    --port $PORT --served-model-name q38-27b --host 127.0.0.1 --tensor-parallel-size 1 --max-model-len 163840 \
    --enable-prefix-caching --language-model-only --kv-cache-dtype fp8 $XA > $D/logs/$L.server.log 2>&1 < /dev/null &
  PID=$!; ok=0
  for j in $(seq 1 240); do
    kill -0 $PID 2>/dev/null || break
    curl -s -o /dev/null -m 2 http://127.0.0.1:$PORT/health && { ok=1; break; }
    sleep 5
  done
  if [ $ok = 1 ]; then
    say "$L ready after about $((j*5)) s; kernels: $(grep -E 'utils.py:[0-9]+\] +linear +\|' $D/logs/$L.server.log | sed 's/^.*utils.py:[0-9]*\] *//' | cut -c1-70 | tr -s ' ' | tr '\n' ';')"
    ( while kill -0 $PID 2>/dev/null; do echo "$(date -u +%T),$(nvidia-smi -i $BUS --query-gpu=power.draw,temperature.gpu,clocks.sm,fan.speed --format=csv,noheader,nounits)"; sleep 2; done ) > $D/logs/$L.gpu.csv 2>/dev/null &
    python3 -I $D/../qbench4.py $PORT $D/raw/$L.json q38-27b > $D/logs/$L.bench.out 2>&1; say "$L bench rc=$? $(tail -1 $D/logs/$L.bench.out | cut -c1-500)"
  else
    say "$L FAILED to start: $(grep -iE 'error|Traceback' $D/logs/$L.server.log | tail -3 | tr '\n' ' ' | cut -c1-500)"
  fi
  kill -TERM -$PID 2>/dev/null; for j in $(seq 1 40); do kill -0 $PID 2>/dev/null || break; sleep 1; done; kill -KILL -$PID 2>/dev/null
  sleep 5
  echo "$(date -u +%FT%TZ) STOP qwen4-bench $L on :$PORT; GPU $GI memory now $(nvidia-smi -i $BUS --query-gpu=memory.used --format=csv,noheader)" >> $HOME/llms/service-log.txt
  say "STOP $L; GPU $GI $(nvidia-smi -i $BUS --query-gpu=memory.used --format=csv,noheader); $(awk -F, '$2>150{n++; c+=$4; p+=$2} {if($3>t)t=$3} END{if(n)printf "under load: mean SM clock %.0f MHz, mean power %.0f W, max %s C", c/n, p/n, t}' $D/logs/$L.gpu.csv 2>/dev/null)"
done
say "AB-DONE $TAG"

#!/bin/bash
# final600b.sh: reduced A/B with the SE power limit at 600 W. The full sweep tripped the 80 C guard at 48 streams (445 W),
# so this run stops at 8 streams, one round, no prefill: about 60 s of load per start, and waits for 52 C before each start.
# Owner's word 2026-12-07 ("if you want to run an uncapped full throttle on the SE, you're good to that").
# Only the SE power limit is changed; the fan follower is not touched. Guard at 78 C; the exit trap restores 300 W.
Q=$HOME/llms/qwen4; B=$Q/bench/pr; BUS=00000000:01:00.0; cd $B
say(){ echo "$(date -u +%FT%TZ) $*" >> $B/final600b.log; }
cap(){ sudo -n nvidia-smi -i $BUS -pl $1 > /dev/null && echo "$(date -u +%FT%TZ) qwen4-bench pr: SE power limit set to $1 W" >> $HOME/llms/service-log.txt; }
temp(){ nvidia-smi -i $BUS --query-gpu=temperature.gpu --format=csv,noheader,nounits | cut -d. -f1 | tr -d ' '; }
restore(){ cap 300; [ -n "$GUARD" ] && kill $GUARD 2>/dev/null; say "RESTORE: SE limit now $(nvidia-smi -i $BUS --query-gpu=power.limit --format=csv,noheader)"; }
trap restore EXIT; trap 'exit 9' INT TERM
sudo -n true || { say "no sudo"; exit 3; }; [ -e $Q/bench/SE.lock ] && { say "SE.lock present"; exit 3; }
rm -f $B/TRIPPED-600b
( while sleep 1; do t=$(temp); if [ -z "$t" ] || [ "$t" -ge 78 ]; then sudo -n nvidia-smi -i $BUS -pl 300 >/dev/null; touch $B/TRIPPED-600b; say "GUARD TRIP temp=$t: limit back to 300 W, stopping"
      pkill -TERM -f "ab3.sh 0 .* se-final600b"; pkill -TERM -u $USER -f "vllm serve .*--port 30010"; exit 0; fi; done ) & GUARD=$!
export SWEEP_CS="2 4 8" ROUNDS=1 NOPF=1
i=0
for A in SF PF PF SF SF PF PF SF; do i=$((i+1))
  [ -e $B/TRIPPED-600b ] && break
  for w in $(seq 1 120); do [ "$(temp)" -le 52 ] && break; sleep 3; done
  cap 600; say "start $i $A at $(temp) C, limit $(nvidia-smi -i $BUS --query-gpu=power.limit --format=csv,noheader)"
  ORDER="$A" ./ab3.sh 0 $BUS 30010 se-final600b-$i >> ab-final600b.nohup 2>&1
  cap 300
done
say "FINAL600B-DONE (tripped: $([ -e $B/TRIPPED-600b ] && echo yes || echo no))"

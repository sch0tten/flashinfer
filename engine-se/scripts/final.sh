#!/bin/bash
# final.sh: after the diagnostic run ends, (1) the final A/B at the 300 W cap, then (2) the same A/B with the SE power
# limit at 600 W. Every start tunes from its own empty tuner cache. Order SF PF PF SF SF PF PF SF.
# Owner's word 2026-12-07 for step 2 ("if you want to run an uncapped full throttle on the SE, you're good to that").
# Only the SE power limit is changed; the fan follower is not touched. Guard: >= 80 C on the SE puts the limit back to
# 300 W and stops the uncapped run. The exit trap restores 300 W.
Q=$HOME/llms/qwen4; B=$Q/bench/pr; BUS=00000000:01:00.0; cd $B
say(){ echo "$(date -u +%FT%TZ) $*" >> $B/final.log; }
cap(){ sudo -n nvidia-smi -i $BUS -pl $1 > /dev/null && echo "$(date -u +%FT%TZ) qwen4-bench pr: SE power limit set to $1 W" >> $HOME/llms/service-log.txt; }
restore(){ cap 300; [ -n "$GUARD" ] && kill $GUARD 2>/dev/null; say "RESTORE: SE limit now $(nvidia-smi -i $BUS --query-gpu=power.limit --format=csv,noheader)"; }
trap restore EXIT; trap 'exit 9' INT TERM
until grep -q "AB-DONE\|abort" $B/engine-se-diag/logs/ab.log; do sleep 10; done
say "step 1: A/B at 300 W"; ORDER="SF PF PF SF SF PF PF SF" ./ab3.sh 0 $BUS 30010 se-final300 > ab-final300.nohup 2>&1; say "step 1 rc=$?"
grep -q "AB-DONE" $B/engine-se-final300/logs/ab.log || { say "step 1 incomplete: no uncapped run"; exit 4; }
sudo -n true || { say "no sudo: no uncapped run"; exit 3; }
[ -e $Q/bench/SE.lock ] && { say "SE.lock present: abort"; exit 3; }
rm -f $B/TRIPPED-600
( while sleep 1; do t=$(nvidia-smi -i $BUS --query-gpu=temperature.gpu --format=csv,noheader,nounits | cut -d. -f1 | tr -d ' ')
    if [ -z "$t" ] || [ "$t" -ge 80 ]; then sudo -n nvidia-smi -i $BUS -pl 300 >/dev/null; touch $B/TRIPPED-600; say "GUARD TRIP temp=$t: limit back to 300 W, stopping the uncapped run"
      pkill -TERM -f "ab3.sh 0 .* se-final600"; pkill -TERM -u $USER -f "vllm serve .*--port 30010"; exit 0; fi; done ) & GUARD=$!
say "step 2: A/B at 600 W"; cap 600; sleep 2; say "limit now $(nvidia-smi -i $BUS --query-gpu=power.limit --format=csv,noheader)"
ORDER="SF PF PF SF SF PF PF SF" ./ab3.sh 0 $BUS 30010 se-final600 > ab-final600.nohup 2>&1; say "step 2 rc=$?"
cap 300; say "FINAL-DONE (tripped: $([ -e $B/TRIPPED-600 ] && echo yes || echo no))"

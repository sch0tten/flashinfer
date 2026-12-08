# Evidence for "perf(gemm): small-M NVFP4 tiles for the SM120 b12x dense GEMM"

Raw data behind the Nsight Compute table and the end-to-end power and energy numbers in the FlashInfer PR. The
scripts are copied as they ran. Their absolute paths point to my lab host and will need editing to run elsewhere.

## nsight-maxq/: Nsight Compute, RTX PRO 6000 Blackwell Max-Q (300 W, bare metal)

- `maxq.ncu-repz`: the full report (12 kernels: 3 shapes x M=1,32 x 64-row plan / small-M plan). Saved compressed by
  Nsight Compute 2026.3.1. Open it with `ncu --import maxq.ncu-repz` or `ncu-ui`, version 2026.3 or later.
- `maxq.raw.csv`: `ncu --import maxq.ncu-repz --page raw --csv`.
- `maxq.out`: profiler stdout, with the case order (`CASE ...` lines).
- `nprof.py`: the profiled program. It runs one launch per case, between `cudaProfilerStart`/`Stop`, after 3 warm-up
  launches.
- `nsum.py`: prints the PR table from `maxq.out` and `maxq.raw.csv`.

Command, as recorded in the report:

```
ncu --profile-from-start off --set full --import-source no --cache-control all --clock-control none \
    --target-processes all -f -o maxq python nprof.py
```

PR column to metric:

| PR column | Metric |
|---|---|
| Kernel time | `gpu__time_duration.sum` |
| Tensor pipe active | `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active` |
| Warp instructions | `smsp__inst_executed.sum` |
| DRAM read, % of peak | `dram__bytes_op_read.sum.pct_of_peak_sustained_elapsed` |

`--cache-control all` flushes the caches before every replay pass. `--clock-control none` leaves the GPU clocks
unlocked, so the card ran at its own boost clock under its 300 W limit, as it does in service.

## engine-se/: vLLM end to end, RTX PRO 6000 Blackwell Server Edition (bare metal)

- `engine-se-final300/`: 8 interleaved engine starts at the 300 W limit (S P P S S P P S).
- `engine-se-final600b-1..8/`: 8 interleaved starts with the limit at 600 W (1 to 8 streams, no prefill phase).
- In file names, `SF` is stock FlashInfer 0.7.6.post1 and `PF` is the same with this patch. Both have an empty
  autotune cache at every start.
- `logs/ab.log`: start and stop of each engine, with the per-start summary (mean SM clock, mean power, max temperature).
- `logs/*.gpu.csv`: the power samples. `raw/*.json`: the client results, including the full greedy identity text.
- `scripts/ab3.sh`: starts each engine and samples the GPU. `scripts/qbench4.py`: the client.
  `scripts/final.sh`, `scripts/final600b.sh`: the drivers that set the power limit around each run.
  `scripts/energy.py`: the energy integration below.

### Power and energy method

- **Source:** board power from `nvidia-smi --query-gpu=power.draw,temperature.gpu,clocks.sm,fan.speed`. It is
  sampled every 2 s (2.03 to 2.06 s mean interval, nvidia-smi latency included) from the moment the engine answers
  `/health` until it is stopped, so compile and autotune at start-up are outside the window.
- **Window:** a sample counts as load when `power.draw > 150 W`. Idle on this card is about 80 to 100 W. Each start has
  one or two transition samples (115 to 235 W) at the edges of the load, which fall on either side of the threshold. The "mean GPU power under load" and "sustained SM clock" in the PR are plain
  means over those samples for the whole start, across all concurrency levels of that start. They are not per
  concurrency level.
- **Energy:** each load sample times the interval to the next sample, summed (`scripts/energy.py`). Every start
  generates the same fixed number of output tokens (`min_tokens = max_tokens`, `ignore_eos`). At 600 W that is
  6,850 tokens: 50 warm-up, 200 identity, 4 x 600 single-stream decode, and 2, 4 and 8 streams x 300 tokens. So the
  energy ratio between arms is the energy-per-token ratio.

At 600 W, the integrated energy per start was:

| Arm | Starts | Energy per start | Per output token |
|---|---|---|---|
| Stock | 18.43, 18.50, 18.47, 18.41 kJ | 18.45 kJ | 2.69 J |
| Patched | 15.33, 15.29, 15.28, 15.27 kJ | 15.29 kJ | 2.23 J |

That is 17.1% less energy for the same work. It agrees with the estimate from the means: power ratio 325.4 / 376.5 W
divided by the 3.3 to 5.5% throughput gain gives 16 to 18%.

Limits of the method:
- The samples are 2 s apart, so the load window of a start (47 to 49 s) is resolved to about one sample.
- `power.draw` is the driver's board power reading, not a wall-plug measurement.
- Throughput comes from the client's per-phase timings, while power is averaged over the whole start.

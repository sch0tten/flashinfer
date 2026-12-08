"""nprof.py: one profiled b12x NVFP4 GEMM per case and plan, for Nsight Compute (--profile-from-start off).
Order of the profiled kernels: for each (n, k), for each m: 64-row plan, then the small-M plan. Prints the case list."""
import os, torch
import flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x as W
from flashinfer.gemm.gemm_base import _b12x_gemm_fp4_runner
from flashinfer.utils import get_compute_capability, get_device_sm_count
dev = torch.device("cuda"); g = torch.Generator(device="cpu").manual_seed(3)
SMS = get_device_sm_count(dev); major, minor = get_compute_capability(dev)
NK = [tuple(int(v) for v in s.split("x")) for s in os.getenv("NP_SHAPES", "5120x17408,34816x5120,5120x5120").split(",")]
MS = [int(v) for v in os.getenv("NP_MS", "1,32").split(",")]
def sf(rows, k):
    return torch.randint(0x30, 0x48, ((rows + 127) // 128 * 128, (k // 16 + 3) // 4 * 4), generator=g, dtype=torch.uint8).to(dev).view(torch.float8_e4m3fn)
runner = _b12x_gemm_fp4_runner(major, minor, True, torch.bfloat16, True)
cud = torch.cuda.cudart(); alpha = torch.tensor(1.0, device=dev)
for n, k in NK:
    b = torch.randint(0, 256, (n, k // 2), generator=g, dtype=torch.uint8).to(dev); sb = sf(n, k)
    for m in MS:
        a = torch.randint(0, 256, (m, k // 2), generator=g, dtype=torch.uint8).to(dev); sa = sf(m, k)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        inputs = [a, b.t(), sa, sb.t(), alpha, torch.bfloat16, out, 16, True, None]
        old = W._select_default_dense_gemm_plan(m, n, k, SMS, expected_m=m)
        new = W._select_default_dense_gemm_plan(m, n, k, SMS, expected_m=m, allow_small_m_fp4=True)
        # the 64-row plan must run at the default K depth, so it gets its own runner call with the tile forced
        for name, tactic in (("old", (old.mma_tiler_mn, (1, 1), old.swap_ab, False, "sm120", None)), ("new", None)):
            for _ in range(3): runner.forward(inputs, tactic=tactic)
            torch.cuda.synchronize()
            cud.cudaProfilerStart(); runner.forward(inputs, tactic=tactic); torch.cuda.synchronize(); cud.cudaProfilerStop()
            tile = old.mma_tiler_mn if name == "old" else new.mma_tiler_mn
            print(f"CASE n={n} k={k} m={m} plan={name} tile={tile[0]}x{tile[1]}", flush=True)

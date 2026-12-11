"""
mm, addmm, bmm (and baddbmm): what each computes, which BLAS library runs it,
and what it costs.  Companion to https://topnotchnote.com/gpu/pytorch_blas_backends

Runs on any CUDA or ROCm build of PyTorch.  On ROCm, torch.cuda is the HIP
backend, preferred_blas_library("cublas") means hipBLAS/rocBLAS and "cublaslt"
means hipBLASLt.

  python pytorch_mm_addmm_bmm.py            # all parts
  python pytorch_mm_addmm_bmm.py check      # part 1 only (the maths)

Parts
  1. check   : mm, addmm, bmm, baddbmm against their definitions
  2. route   : which ATen op and which GPU kernel each call produces,
               under the default library and under cuBLASLt
  3. bias    : x W^T + b as mm-then-add versus one addmm
  4. batch   : 32 heads of Q K^T as a bmm versus a Python loop of mm
  5. who     : which library API each call reaches, read from the cuBLAS and
               cuBLASLt logs (Nvidia only; one child process per case)

  DISABLE_ADDMM_CUDA_LT=1 python pytorch_mm_addmm_bmm.py bias who
               # the same, with addmm's cuBLASLt bias path switched off
"""
import os, re, subprocess, sys, statistics, torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

dev = "cuda"
torch.manual_seed(0)
torch.backends.cuda.matmul.allow_tf32 = False   # keep FP32 exact for the checks


def close(a, b):
    return torch.allclose(a, b, rtol=1e-4, atol=1e-4)


# ------------------------------------------------------------------ 1. maths
def part_check():
    print("== 1. definitions")
    M, K, N, B = 64, 48, 32, 8
    A = torch.randn(M, K, device=dev)
    Bm = torch.randn(K, N, device=dev)
    C = torch.randn(M, N, device=dev)
    bias = torch.randn(N, device=dev)          # 1-D, broadcast over rows
    ref = torch.matmul(A.double(), Bm.double()).float()

    print("mm(A,B)                 == AB          :", close(torch.mm(A, Bm), ref))
    out = torch.addmm(C, A, Bm, beta=0.5, alpha=2.0)
    print("addmm(C,A,B,b=.5,a=2)   == .5C + 2AB   :", close(out, 0.5 * C + 2.0 * ref))
    print("addmm(bias,A,B)         == AB + bias   :", close(torch.addmm(bias, A, Bm), ref + bias))

    X = torch.randn(B, M, K, device=dev)
    Y = torch.randn(B, K, N, device=dev)
    Z = torch.randn(B, M, N, device=dev)
    loop = torch.stack([torch.mm(X[i], Y[i]) for i in range(B)])
    print("bmm(X,Y)[i]             == X[i]Y[i]    :", close(torch.bmm(X, Y), loop))
    print("baddbmm(Z,X,Y)          == Z + bmm     :", close(torch.baddbmm(Z, X, Y), Z + loop))

    for name, fn in [("mm with a 3-D input", lambda: torch.mm(X, Y)),
                     ("bmm with 2-D inputs", lambda: torch.bmm(A, Bm)),
                     ("mm, K mismatch", lambda: torch.mm(A, A))]:
        try:
            fn(); print(f"{name:24s}: accepted")
        except RuntimeError as e:
            print(f"{name:24s}: RuntimeError: {str(e).splitlines()[0]}")
    print("mm broadcasts?          : no; matmul does:",
          tuple(torch.matmul(X, Bm).shape), "from", tuple(X.shape), "times", tuple(Bm.shape))


# ------------------------------------------------------------------ 2. routing
def trace(fn):
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        fn(); torch.cuda.synchronize()
    ops = [e.name for e in p.events() if e.name.startswith("aten::")
           and e.name in ("aten::mm", "aten::addmm", "aten::bmm", "aten::baddbmm",
                          "aten::add", "aten::add_", "aten::_unsafe_view", "aten::view",
                          "aten::reshape", "aten::expand", "aten::linear", "aten::matmul")]
    kern = [e.name for e in p.events() if e.device_type.name == "CUDA"]
    seen, uniq = set(), []
    for o in ops:
        if o not in seen:
            seen.add(o); uniq.append(o)
    return uniq, kern


def part_route():
    print("\n== 2. routing (ATen ops seen, GPU kernels launched)")
    T, IN, OUT, H, S, D = 512, 1024, 4096, 32, 512, 64
    x = torch.randn(T, IN, device=dev)
    x3 = torch.randn(4, T // 4, IN, device=dev)
    W = torch.randn(OUT, IN, device=dev)
    b = torch.randn(OUT, device=dev)
    q = torch.randn(H, S, D, device=dev)
    k = torch.randn(H, S, D, device=dev)
    cases = [
        ("matmul(x, W.T)", lambda: torch.matmul(x, W.t())),
        ("matmul(x, W.T) + b", lambda: torch.matmul(x, W.t()) + b),
        ("addmm(b, x, W.T)", lambda: torch.addmm(b, x, W.t())),
        ("F.linear(x, W, b)  2-D x", lambda: F.linear(x, W, b)),
        ("F.linear(x3, W, b) 3-D x", lambda: F.linear(x3, W, b)),
        ("bmm(q, k^T)", lambda: torch.bmm(q, k.transpose(1, 2))),
        ("matmul(q, k^T)  3-D, 3-D", lambda: torch.matmul(q, k.transpose(1, 2))),
        ("matmul(x3, W.T) 3-D, 2-D", lambda: torch.matmul(x3, W.t())),
    ]
    for lib in ("cublas", "cublaslt"):
        torch.backends.cuda.preferred_blas_library(lib)
        print(f"-- preferred_blas_library = {torch.backends.cuda.preferred_blas_library()}")
        for name, fn in cases:
            ops, kern = trace(fn)
            print(f"{name:26s} ops={ops}")
            for kname in kern:
                print(f"{'':26s}   kernel: {kname[:110]}")
    torch.backends.cuda.preferred_blas_library("cublas")


# ------------------------------------------------------------------ timing
def timed(fn, reps=50, rounds=7):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    res = []
    for _ in range(rounds):
        s.record()
        for _ in range(reps):
            fn()
        e.record(); torch.cuda.synchronize()
        res.append(s.elapsed_time(e) / reps)
    return statistics.median(res)


def part_bias():
    print("\n== 3. bias: mm then add, versus one addmm (ms, median)")
    IN, OUT = 1024, 4096
    W = torch.randn(OUT, IN, device=dev)
    b = torch.randn(OUT, device=dev)
    for T in (16, 512):
        x = torch.randn(T, IN, device=dev)
        ref = torch.matmul(x, W.t()) + b
        for lib in ("cublas", "cublaslt"):
            torch.backends.cuda.preferred_blas_library(lib)
            t_mm = timed(lambda: torch.mm(x, W.t()))
            t_two = timed(lambda: torch.mm(x, W.t()) + b)
            t_add = timed(lambda: torch.addmm(b, x, W.t()))
            ok = close(torch.addmm(b, x, W.t()), ref)
            print(f"T={T:4d} lib={lib:8s}  mm alone {t_mm:7.3f}  mm+add {t_two:7.3f}"
                  f"  addmm {t_add:7.3f}  addmm/mm+add {t_add / t_two:5.2f}  match={ok}")
    torch.backends.cuda.preferred_blas_library("cublas")


def part_batch():
    print("\n== 4. batch: 32 heads of Q K^T (ms, median)")
    H, D = 32, 64
    for S in (128, 512):
        q = torch.randn(H, S, D, device=dev)
        kt = torch.randn(H, S, D, device=dev).transpose(1, 2)
        ref = torch.bmm(q, kt)
        loop = lambda: [torch.mm(q[h], kt[h]) for h in range(H)]
        ok = close(torch.stack(loop()), ref)
        t_bmm = timed(lambda: torch.bmm(q, kt))
        t_loop = timed(loop, reps=10)
        flops = 2 * H * S * S * D
        print(f"S={S:4d}  bmm {t_bmm:7.3f} ({flops / t_bmm / 1e6:6.1f} GFLOPS)"
              f"  loop of {H} mm {t_loop:7.3f}  loop/bmm {t_loop / t_bmm:5.1f}x  match={ok}")


# ------------------------------------------------------------------ 5. who
CASES = {
    "mm":      lambda x, W, b, q, k: torch.mm(x, W.t()),
    "addmm":   lambda x, W, b, q, k: torch.addmm(b, x, W.t()),
    "linear":  lambda x, W, b, q, k: F.linear(x, W, b),
    "bmm":     lambda x, W, b, q, k: torch.bmm(q, k.transpose(1, 2)),
    "baddbmm": lambda x, W, b, q, k: torch.baddbmm(q[:, :, :1].expand(-1, -1, 512).contiguous(),
                                                   q, k.transpose(1, 2)),
}


def one(case, lib):
    torch.backends.cuda.preferred_blas_library(lib)
    x = torch.randn(512, 1024, device=dev); W = torch.randn(4096, 1024, device=dev)
    b = torch.randn(4096, device=dev)
    q = torch.randn(32, 512, 64, device=dev); k = torch.randn(32, 512, 64, device=dev)
    CASES[case](x, W, b, q, k)            # warm-up: handles, workspaces, first-call logs
    torch.cuda.synchronize()
    print("=== START", flush=True)
    CASES[case](x, W, b, q, k)
    torch.cuda.synchronize()
    print("=== END", flush=True)


def part_who():
    print("\n== 5. who: library API calls logged for one call of each op")
    env = dict(os.environ, CUBLAS_LOGINFO_DBG="1", CUBLAS_LOGDEST_DBG="stdout",
               CUBLASLT_LOG_LEVEL="2")
    for lib in ("cublas", "cublaslt"):
        for case in CASES:
            out = subprocess.run([sys.executable, __file__, "_one", case, lib], env=env,
                                 capture_output=True, text=True).stdout
            body = out.split("=== START", 1)[-1].split("=== END", 1)[0]
            calls = re.findall(r"(cublasLt\w*Matmul\w*|cublas[SDHG]\w*gemm\w*)", body)
            epi = sorted(set(re.findall(r"EPILOGUE[=_:]*\s*(\w+)|epilogue=(\w+)", body)))
            seen = []
            for c in calls:
                if c not in seen:
                    seen.append(c)
            print(f"lib={lib:8s} {case:8s} -> {seen}  epilogue={[e for t in epi for e in t if e]}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_one"]:
        one(sys.argv[2], sys.argv[3]); sys.exit(0)
    print(torch.__version__, torch.version.cuda or torch.version.hip,
          torch.cuda.get_device_name(0))
    print("default preferred_blas_library:", torch.backends.cuda.preferred_blas_library())
    want = sys.argv[1:] or ["check", "route", "bias", "batch", "who"]
    for w in want:
        {"check": part_check, "route": part_route, "bias": part_bias,
         "batch": part_batch, "who": part_who}[w]()

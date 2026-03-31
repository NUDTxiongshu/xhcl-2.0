#!/usr/bin/env python3
import math
import os
from dataclasses import dataclass
from typing import List

import torch

data_sizes_mb = [
    0.10,
    0.20, 0.39,
    0.78,
    1.56,
    2.00, 4.00, 8.00,
    10.00, 20.00, 30.00, 40.00, 50.00, 60.00, 70.00, 80.00, 90.00, 100.00,
]


def choose_channels(mb: float) -> int:
    if mb <= 0.2:
        return 32
    if mb <= 1.0:
        return 64
    if mb <= 8.0:
        return 96
    if mb <= 40.0:
        return 128
    return 256


@dataclass
class ConvCase:
    target_mb: float
    n: int
    cin: int
    cout: int
    h: int
    w: int
    k: int
    pad: int
    stride: int
    actual_mb: float


def make_case(mb: float) -> ConvCase:
    n = 1
    cin = choose_channels(mb)
    cout = cin
    k_env = os.getenv("KERNEL_SIZE")
    k = int(k_env) if k_env and k_env.isdigit() and int(k_env) > 0 else 3
    pad_env = os.getenv("KERNEL_PAD")
    pad = int(pad_env) if pad_env and pad_env.lstrip("-+").isdigit() else (k // 2)
    stride = 1
    total_bytes = mb * 1024.0 * 1024.0
    h = int(math.sqrt(total_bytes / (n * cin * 4.0)))
    if h < 1:
        h = 1
    w = h
    actual_mb = (n * cin * h * w * 4.0) / (1024.0 * 1024.0)
    return ConvCase(mb, n, cin, cout, h, w, k, pad, stride, actual_mb)


def build_cases() -> List[ConvCase]:
    return [make_case(mb) for mb in data_sizes_mb]


def gflops_for_case(case: ConvCase, time_ns: float) -> float:
    grad_in_size = case.n * case.cin * case.h * case.w
    total_ops = 2.0 * grad_in_size * case.cout * case.k * case.k
    return total_ops / time_ns


def run_case(case: ConvCase, warmup: int = 10, iters: int = 50):
    device = torch.device("cuda")
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True

    x = torch.randn(case.n, case.cin, case.h, case.w, device=device, requires_grad=True)
    conv = torch.nn.Conv2d(case.cin, case.cout, kernel_size=case.k, stride=case.stride, padding=case.pad, bias=False).to(device)
    conv.weight.requires_grad = False

    for _ in range(warmup):
        out = conv(x)
        out.sum().backward()
        x.grad.zero_()

    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    times = []
    for _ in range(iters):
        start.record()
        out = conv(x)
        out.sum().backward()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))  # ms
        x.grad.zero_()

    median_ms = float(torch.median(torch.tensor(times)))
    time_ns = median_ms * 1e6
    return time_ns, gflops_for_case(case, time_ns)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available for PyTorch benchmark")

    cases = build_cases()
    print("Running PyTorch (CUDA/cuDNN) conv2d backward-data (FP32)...")
    header = (
        f"| {'No':>2} | {'tgtMB':>8} | {'actMB':>8} | {'N,Cin,Cout':>14} | {'H':>6} | {'W':>6} | "
        f"{'Time(ns)':>12} | {'GFLOPS':>12} |"
    )
    sep = "|" + "-" * (len(header) - 2) + "|"
    print(header)
    print(sep)

    for idx, case in enumerate(cases, 1):
        t_ns, gflops = run_case(case)
        print(
            f"| {idx:2d} | {case.target_mb:8.2f} | {case.actual_mb:8.2f} | "
            f"{('1,' + str(case.cin) + ',' + str(case.cout)):>14} | {case.h:6d} | {case.w:6d} | "
            f"{t_ns:12.0f} | {gflops:12.2f} |"
        )


if __name__ == "__main__":
    main()

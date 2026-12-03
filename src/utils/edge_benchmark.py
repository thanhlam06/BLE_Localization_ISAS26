import os
import time
import tempfile
import torch
import torch.nn as nn


def benchmark_model_cpu_edge(
    model_fp32: nn.Module, input_shape: tuple = (1, 10, 46), n_runs: int = 1000, warmup: int = 50
) -> dict:
    """
    Single-thread CPU Edge Deployment Benchmark:
      - Parameter count
      - FP32 & PyTorch Dynamic INT8 quantized disk footprint (KB)
      - Single-sample inference latency (ms/frame averaged over `n_runs` on 1 CPU thread)
    """
    torch.set_num_threads(1)
    model_fp32.eval()
    n_params = sum(p.numel() for p in model_fp32.parameters() if p.requires_grad)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        p_fp32 = tf.name
    torch.save(model_fp32.state_dict(), p_fp32)
    fp32_kb = os.path.getsize(p_fp32) / 1024.0
    os.remove(p_fp32)

    model_int8 = torch.ao.quantization.quantize_dynamic(model_fp32, {nn.Linear, nn.GRU}, dtype=torch.qint8)
    model_int8.eval()
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        p_int8 = tf.name
    torch.save(model_int8.state_dict(), p_int8)
    int8_kb = os.path.getsize(p_int8) / 1024.0
    os.remove(p_int8)

    x = torch.randn(*input_shape)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model_fp32(x)
            _ = model_int8(x)

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model_fp32(x)
    fp32_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = model_int8(x)
    int8_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    return {
        "n_params": int(n_params),
        "fp32_size_kb": round(fp32_kb, 1),
        "int8_size_kb": round(int8_kb, 1),
        "fp32_latency_ms": round(fp32_ms, 3),
        "int8_latency_ms": round(int8_ms, 3),
        "algorithmic_latency_s": 0.0,
    }

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def _nvidia_smi(query: str) -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-{query}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return out.stdout.strip() or out.stderr.strip() or "(no output)"
    except Exception as exc:
        return f"(nvidia-smi failed: {exc})"

def _benchmark_dml(device_id: int, size: int = 320, runs: int = 4) -> dict | None:
    try:
        import onnxruntime as ort
    except Exception:
        return None
    model = ROOT / "weights" / "realesr-general-x4v3.onnx"
    if not model.exists():
        return None
    opts = ort.SessionOptions()
    opts.enable_mem_pattern = False
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        session = ort.InferenceSession(
            str(model), sess_options=opts, providers=[("DmlExecutionProvider", {"device_id": device_id})]
        )
    except Exception as exc:
        print(f"  DirectML adapter {device_id}: unavailable ({exc})")
        return None
    node = session.get_inputs()[0]
    dtype = np.float16 if "float16" in node.type else np.float32
    rng = np.random.default_rng(7)
    patch = rng.random((1, 3, size, size), dtype=np.float32).astype(dtype)
    session.run(None, {node.name: patch})
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        out = session.run(None, {node.name: patch})[0]
        times.append((time.perf_counter() - t0) * 1000.0)
    apps = _nvidia_smi("compute-apps=pid,process_name,used_memory")
    gpu = _nvidia_smi("gpu=utilization.gpu,memory.used,power.draw")
    return {
        "device_id": device_id,
        "tile": size,
        "median_ms": round(float(np.median(times)), 1),
        "min_ms": round(float(np.min(times)), 1),
        "output_shape": tuple(out.shape),
        "providers": session.get_providers(),
        "compute_apps": apps,
        "gpu_snapshot": gpu,
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", help="benchmark adapter 0 vs the selected adapter")
    parser.add_argument("--no-smi", action="store_true", help="skip nvidia-smi output")
    args = parser.parse_args()

    ok = True
    print(f"Python: {sys.executable}")
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}")

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        gpu_name = torch.cuda.get_device_name(0) if cuda_ok else None
        print(f"PyTorch {torch.__version__}: CUDA available={cuda_ok}, device={gpu_name}")
        if not args.no_smi and cuda_ok:
            cap = torch.cuda.get_device_capability(0)
            print(f"  compute capability={cap[0]}.{cap[1]}, VRAM={torch.cuda.get_device_properties(0).total_memory // (1024**2)} MiB")
    except Exception as exc:
        print(f"PyTorch: not available ({exc})")

    try:
        import onnxruntime as ort

        print(f"ONNX Runtime {ort.__version__}: {ort.get_available_providers()}")
        from app.onnx_runtime import _detect_best_dml_adapter, active_provider_label, get_best_providers

        dev_id, dev_name = _detect_best_dml_adapter()
        print(f"  DirectML auto-selection: device_id={dev_id} ({dev_name})")
        print(f"  Provider label: {active_provider_label()}")
        print(f"  Providers: {get_best_providers()}")
        if "DmlExecutionProvider" not in ort.get_available_providers():
            print("  [FAIL] DirectML provider is not installed in this Python environment.")
            ok = False
        elif "NVIDIA" not in (dev_name or "").upper():
            print("  [WARN] Auto-selected adapter is not NVIDIA.")
            ok = False
        else:
            print("  [OK] DirectML resolves to the NVIDIA RTX GPU.")

        if args.bench:
            print("\nBenchmarking Real-ESRGAN x4v3 DirectML (auto-selected adapter vs the other adapter):")
            results = []
            other_id = 1 if dev_id == 0 else 0
            for dev in (dev_id, other_id):
                res = _benchmark_dml(dev)
                if res:
                    results.append(res)
                    tag = "auto-selected" if dev == dev_id else "other"
                    print(f"  adapter {dev} ({tag}): median {res['median_ms']} ms, min {res['min_ms']} ms, output {res['output_shape']}")
                    if res["compute_apps"].strip() not in {"", "(no output)"}:
                        print(f"    nvidia-smi compute apps: {res['compute_apps'].replace(chr(10), ' | ')}")
                        print(f"    nvidia-smi GPU snapshot: {res['gpu_snapshot'].replace(chr(10), ' | ')}")
            winner = next((r for r in results if r["device_id"] == dev_id), None)
            if winner and len(results) >= 2:
                other = next(r for r in results if r["device_id"] != dev_id)
                print(
                    f"  RTX speedup: {other['median_ms'] / winner['median_ms']:.1f}x faster than "
                    f"adapter {other['device_id']}"
                )
    except Exception as exc:
        print(f"ONNX Runtime: not available ({exc})")
        ok = False

    if not args.no_smi:
        print("\nnvidia-smi:")
        print("  " + _nvidia_smi("gpu=name,driver_version,memory.total,utilization.gpu,memory.used,power.draw").replace("\n", " | "))

    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())

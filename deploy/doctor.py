#!/usr/bin/env python3
"""Machine check for the RobotOps ground-copilot kit.

Prints what this computer has, whether the 3B VLM can run on it, and runs the
offline self-tests. Nothing is installed or changed.

Usage:
  python deploy/doctor.py
  python deploy/doctor.py --out deploy_out/doctor.txt
  python deploy/doctor.py --skip-selftest
"""
from __future__ import annotations

import argparse
import importlib.metadata as md
import io
import os
import platform
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import robotops_vlm as rv  # noqa: E402

PACKAGES = [
    "torch", "torchvision", "transformers", "peft", "accelerate", "qwen-vl-utils",
    "pillow", "numpy", "opencv-python", "opencv-python-headless", "huggingface_hub",
]


def total_ram_gb():
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = MS()
            ms.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            return round(ms.ullTotalPhys / 1024**3, 1)
        if sys.platform == "darwin":
            import subprocess

            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
            return round(int(out.strip()) / 1024**3, 1)
        for line in open("/proc/meminfo", encoding="utf-8"):
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024**2, 1)
    except Exception:
        pass
    return None


def cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform.startswith("linux"):
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine() or "unknown"


def package_versions() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            out[name] = md.version(name)
        except Exception:
            pass
    return out


def torch_info() -> dict:
    info = {}
    try:
        import torch
    except Exception as exc:
        info["error"] = f"torch is not installed ({type(exc).__name__})"
        return info
    info["version"] = torch.__version__
    try:
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            info["gpu"] = torch.cuda.get_device_name(0)
            info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
    except Exception:
        info["cuda"] = False
    try:
        fn = getattr(torch.cpu, "_is_avx512_bf16_supported", None)
        info["fast_bf16"] = bool(fn()) if fn is not None else False
    except Exception:
        info["fast_bf16"] = False
    try:
        info["capability"] = torch.backends.cpu.get_cpu_capability()
    except Exception:
        pass
    return info


def verdict(gpu: bool, fast_bf16: bool, ram_gb) -> str:
    if gpu:
        return ("GPU found. The 3B model should run. Measure it: "
                "python deploy/bench_local.py --limit 3")
    if ram_gb is None:
        return "RAM could not be read. Try: python deploy/bench_local.py --limit 3"
    if fast_bf16 and ram_gb >= 12:
        return (f"{ram_gb} GB RAM and fast bfloat16 on this CPU. bfloat16 needs about 6-7 GB. "
                "Measure it: python deploy/bench_local.py --limit 3")
    if ram_gb >= 16:
        return (f"{ram_gb} GB RAM, no GPU, no fast bfloat16. float32 needs 12-14 GB, so it fits, "
                "but frames will probably be slow. Measure it: "
                "python deploy/bench_local.py --limit 3")
    if ram_gb >= 7:
        return (f"{ram_gb} GB RAM, no GPU, no fast bfloat16. The 3B model in float32 needs 12-14 GB, "
                "and bfloat16 is about 100x slower on this CPU. This laptop is most likely too small "
                "or too slow for the 3B model. Check with: python deploy/bench_local.py --limit 1 --force")
    return f"{ram_gb} GB RAM is below the minimum (~7 GB) for the 3B model."


def build_report(run_selftest: bool = True) -> tuple[list[str], bool]:
    lines = []
    add = lines.append
    add("== RobotOps laptop doctor ==")
    add("")
    add("MACHINE")
    add(f"  OS           : {platform.platform()}")
    add(f"  Python       : {platform.python_version()} ({sys.executable})")
    add(f"  in venv      : {sys.prefix != sys.base_prefix}")
    add(f"  CPU          : {cpu_name()}")
    add(f"  CPU cores    : {os.cpu_count()}")
    ram = total_ram_gb()
    add(f"  RAM total    : {ram if ram is not None else 'unknown'} GB")
    try:
        free = shutil.disk_usage(rv.REPO_ROOT).free / 1024**3
        add(f"  Disk free    : {free:.1f} GB (repo drive; the model download needs ~10 GB)")
    except Exception:
        pass
    add("")
    add("PACKAGES")
    versions = package_versions()
    have_torch = "torch" in versions
    if not versions:
        add("  none of the required packages are installed yet (run the setup script first)")
    for name in PACKAGES:
        if name in versions:
            add(f"  {name:<20} {versions[name]}")
    if not have_torch:
        add("  torch                not installed")
    ti = torch_info()
    add("")
    add("TORCH / ACCELERATION")
    if "error" in ti:
        add(f"  {ti['error']}")
        gpu, fast_bf16 = False, False
    else:
        gpu = bool(ti.get("cuda"))
        fast_bf16 = bool(ti.get("fast_bf16"))
        add(f"  torch        : {ti.get('version')}")
        add(f"  CUDA GPU     : {'yes - ' + ti.get('gpu', '') + ' (' + str(ti.get('vram_gb')) + ' GB VRAM)' if gpu else 'no'}")
        add(f"  CPU bf16 fast: {'yes (AVX512-BF16/AMX)' if fast_bf16 else 'no'}")
        if ti.get("capability"):
            add(f"  CPU level    : {ti['capability']}")
    add("")
    add("MODEL FILES")
    d = rv.ADAPTER_DIR
    parts = sorted(p.name for p in d.glob("adapter_model.safetensors.part-*"))
    joined = (d / "adapter_model.safetensors").exists()
    add(f"  adapter dir  : {d}")
    add(f"  adapter cfg  : {(d / 'adapter_config.json').exists()}")
    add(f"  split parts  : {len(parts)} ({', '.join(parts) if parts else 'none'})")
    add(f"  joined file  : {joined} (tools join the parts automatically when needed)")
    add(f"  held-out data: {rv.EVAL_DATA.exists()} ({rv.EVAL_DATA})")
    add(f"  benchmark    : {(rv.BENCHMARK_DIR / 'labels.json').exists()} ({rv.BENCHMARK_DIR})")
    add("")
    add("VERDICT")
    add("  " + verdict(gpu, fast_bf16, ram))
    add("  To download the 3B model (~7 GB) now: python deploy/local_infer.py --download-only")
    ok = True
    if run_selftest:
        add("")
        add("SELF-TESTS (offline)")
        import selftest

        buf = io.StringIO()
        ok = selftest.run_logic_tests(stream=buf)
        for line in buf.getvalue().splitlines():
            add("  " + line)
    add("")
    add(f"RESULT: {'DOCTOR OK' if ok else 'SELF-TESTS FAILED'}")
    return lines, ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Check this machine for the RobotOps VLM.")
    ap.add_argument("--out", default=None, help="also write the report to this file")
    ap.add_argument("--skip-selftest", action="store_true")
    args = ap.parse_args()
    lines, ok = build_report(run_selftest=not args.skip_selftest)
    text = "\n".join(lines)
    print(text)
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n", encoding="utf-8")
        print(f"\nSaved report: {p}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

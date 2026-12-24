"""Hardware facts and live usage. Works without an NVIDIA GPU; missing values are None, never invented."""

from __future__ import annotations

import functools
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

import psutil


@functools.cache
def _nvml():
    try:
        import pynvml
        pynvml.nvmlInit()
        return pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
    except Exception:  # no NVIDIA driver
        return None


def _cpu_name() -> str:
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    if platform.system() == "Darwin":
        r = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or platform.machine()
    try:
        m = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.M)
    except OSError:
        m = None
    return m[1].strip() if m else platform.processor() or platform.machine()


@functools.cache
def hardware() -> dict:
    out = {"os": f"{platform.system()} {platform.release()} ({platform.version()})", "cpu": _cpu_name(),
           "cores": psutil.cpu_count(logical=False), "threads": os.cpu_count(),
           "ram_gb": round(psutil.virtual_memory().total / 2**30, 1), "gpu": None, "vram_gb": None, "driver": None}
    n = _nvml()
    if n:
        nv, h = n
        name = nv.nvmlDeviceGetName(h)
        out.update(gpu=name if isinstance(name, str) else name.decode(),
                   vram_gb=round(nv.nvmlDeviceGetMemoryInfo(h).total / 2**30, 1),
                   driver=str(nv.nvmlSystemGetDriverVersion()))
    return out


def usage(disk: Path | None = None) -> dict:
    vm = psutil.virtual_memory()
    out = {"cpu": psutil.cpu_percent(), "ram_used_gb": round((vm.total - vm.available) / 2**30, 1),
           "ram_total_gb": round(vm.total / 2**30, 1), "gpu": None, "decoder": None, "vram_used_gb": None, "vram_total_gb": None,
           "disk_free_gb": round(shutil.disk_usage(disk or Path.home()).free / 2**30, 1)}
    n = _nvml()
    if n:
        nv, h = n
        try:
            m = nv.nvmlDeviceGetMemoryInfo(h)
            out.update(gpu=nv.nvmlDeviceGetUtilizationRates(h).gpu, decoder=nv.nvmlDeviceGetDecoderUtilization(h)[0],
                       vram_used_gb=round(m.used / 2**30, 1), vram_total_gb=round(m.total / 2**30, 1))
        except nv.NVMLError:
            pass
    return out


def free_vram_mb() -> int | None:
    n = _nvml()
    return None if not n else n[0].nvmlDeviceGetMemoryInfo(n[1]).free // 2**20


def batch_for(mb_per_item: float, reserve_mb: int = 1500, maximum: int = 16) -> int:
    """Batch size that fits the memory that is free right now."""
    free = free_vram_mb()
    return 1 if free is None else int(max(1, min(maximum, (free - reserve_mb) / mb_per_item)))

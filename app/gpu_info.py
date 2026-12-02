"""Best-effort detection of the GPUs on this machine (name + PCI bus address).

Used by ``GET /api/devices`` so the UI can show *which* GPU (by PCI bus id,
e.g. ``00000000:01:00.0``) the STT is actually running on.

Detection order:
1. ``pynvml`` (if installed) -- authoritative for NVIDIA cards.
2. ``nvidia-smi --query-gpu`` -- no extra dependency.
3. ``/sys/bus/pci`` scan for display controllers (class 0x03*) -- catches
   AMD / Intel GPUs (e.g. a Radeon over PCIe). Names come from ``lspci``
   when available; otherwise the PCI vendor/device ids are shown.

The result is cached: the GPU topology doesn't change under a running app.
"""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Dict, List, Optional

_cache: Optional[Dict] = None


def _norm_pci(b: str) -> str:
    """NVIDIA returns a 4-hex-digit domain (``0000:01:00.0``); normalise it to
    the 8-hex form (``00000000:01:00.0``) used by lspci / sysfs."""
    parts = b.split(":")
    if len(parts) == 3 and len(parts[0]) == 4:
        parts[0] = "00000000"
    return ":".join(parts).lower()


def _nvidia_gpus() -> List[Dict]:
    out: List[Dict] = []
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            out.append({
                "name": pynvml.nvmlDeviceGetName(h).strip(),
                "pci_id": _norm_pci(pynvml.nvmlDeviceGetPciBusId(h)),
                "vendor": "NVIDIA",
            })
        return out
    except Exception:
        pass
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,pci.bus_id,vendor.name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10,
        )
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) >= 2 and parts[0]:
                    out.append({"name": parts[0], "pci_id": _norm_pci(parts[1]),
                                "vendor": parts[2] if len(parts) > 2 else "NVIDIA"})
            return out
    except Exception:
        pass
    return out


def _lspci_names() -> Dict[str, str]:
    """pci bus id -> human name, from `lspci` (empty if unavailable)."""
    names: Dict[str, str] = {}
    try:
        p = subprocess.run(["lspci", "-nn"], capture_output=True, text=True, timeout=10)
        if p.returncode != 0:
            return names
        for line in p.stdout.splitlines():
            # e.g. "01:00.0 VGA compatible controller: Advanced Micro Devices [AMD]
            #        Radeon RX 9070 (caveat: device name may be wrong) [1002:744c]"
            head = line.split(":", 1)[0].strip()
            if ":" not in head:
                continue
            bus, devfn = head.split(":", 1)
            pci = f"0000:{bus}:{devfn}"
            seg = line.split(":", 1)[1]
            # name = the segment before the [vendor:device] id
            if "[" in seg:
                names[pci] = seg.rsplit("[", 1)[0].strip()
    except Exception:
        pass
    return names


def _sysfs_gpus() -> List[Dict]:
    """Scan /sys/bus/pci for display controllers (class 0x03xx) -- AMD/Intel."""
    out: List[Dict] = []
    try:
        entries = os.listdir("/sys/bus/pci/devices")
    except OSError:
        return out
    names = _lspci_names()
    for dev in entries:
        try:
            cls = open(os.path.join("/sys/bus/pci/devices", dev, "class")).read().strip()
        except OSError:
            continue
        if not cls.startswith("0x03"):
            continue
        pci = dev.lower()
        try:
            vendor = open(os.path.join("/sys/bus/pci/devices", dev, "vendor")).read().strip()
            device = open(os.path.join("/sys/bus/pci/devices", dev, "device")).read().strip()
        except OSError:
            continue
        v = vendor[2:] if vendor.startswith("0x") else vendor
        d = device[2:] if device.startswith("0x") else device
        vendor_name = {"1002": "AMD", "8086": "Intel", "10de": "NVIDIA"}.get(v, f"vendor {v}")
        name = names.get(pci)
        if not name:
            name = f"{vendor_name} GPU ({v}:{d})"
        out.append({"name": name, "pci_id": pci, "vendor": vendor_name})
    # de-dupe against any NVIDIA cards already found (lspci also lists them)
    seen = set()
    deduped = []
    for g in out:
        key = (g["vendor"], g["pci_id"])
        if key not in seen:
            seen.add(key)
            deduped.append(g)
    return deduped


def list_gpus() -> List[Dict]:
    """All detected GPUs. NVIDIA first (authoritative sources), then sysfs."""
    global _cache
    if _cache is not None:
        return _cache["gpus"]
    gpus = _nvidia_gpus()
    found = {(g["vendor"], g["pci_id"]) for g in gpus}
    for g in _sysfs_gpus():
        if (g["vendor"], g["pci_id"]) not in found:
            gpus.append(g)
            found.add((g["vendor"], g["pci_id"]))
    _cache = {"gpus": gpus}
    return gpus


def platform_str() -> str:
    try:
        return f"{platform.system()} {platform.machine()} (Python {platform.python_version()})"
    except Exception:
        return platform.platform()

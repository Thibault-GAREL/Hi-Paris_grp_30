"""Atomic local artifacts, input fingerprints, and runtime measurements."""

from __future__ import annotations

import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

import joblib

GIB = 1024 ** 3


def path_hash(path: Path) -> str:
    """Hash a file in blocks without loading it into memory."""
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_bundle(path: Path, bundle: dict) -> None:
    """Replace the cache only after its new bundle was fully serialized."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".joblib", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        joblib.dump(bundle, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    """Publish a JSON document atomically."""
    with NamedTemporaryFile(dir=path.parent, suffix=".json", delete=False, mode="w", encoding="utf-8") as handle:
        temporary = Path(handle.name)
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def resources(path: Path) -> dict:
    """Read physical availability and this process's peak resident memory."""
    result = {"disk_free_gib": shutil.disk_usage(path).free / GIB, "logical_cpus": os.cpu_count()}
    if os.name == "nt":
        from ctypes import wintypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD), *[
                (field, ctypes.c_ulonglong)
                for field in ("total", "available", "page_total", "page_available",
                              "virtual_total", "virtual_available", "extended")
            ]]

        class ProcessCounters(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("faults", wintypes.DWORD), *[
                (field, ctypes.c_size_t)
                for field in ("peak", "resident", "peak_paged_pool", "paged_pool", "peak_nonpaged_pool",
                              "nonpaged_pool", "commit", "peak_commit")
            ]]

        status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            result.update(physical_gib=status.total / GIB, available_gib=status.available / GIB)
        counters = ProcessCounters(size=ctypes.sizeof(ProcessCounters))
        handle = ctypes.windll.kernel32.GetCurrentProcess
        handle.restype = wintypes.HANDLE
        get_process_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_process_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessCounters), wintypes.DWORD]
        if get_process_memory(handle(), ctypes.byref(counters), counters.size):
            result.update(peak_resident_gib=counters.peak / GIB, peak_commit_gib=counters.peak_commit / GIB)
    else:
        import resource

        divisor = GIB if os.uname().sysname == "Darwin" else 1024 ** 2
        result["peak_resident_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor
    return result

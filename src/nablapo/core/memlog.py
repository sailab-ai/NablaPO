"""Device memory snapshots for run.mem_log: JAX's allocator statistics, the process's device memory as the driver
reports it (nvidia-smi), and Warp's memory pool. Diagnostics only; nothing here changes a computation."""

import os
import subprocess


def snapshot(tag):
    import jax
    out = {"mem": tag}
    try:
        ms = jax.local_devices()[0].memory_stats() or {}
        out.update(jax_in_use_gb=round(ms.get("bytes_in_use", 0) / 1e9, 2),
                   jax_peak_gb=round(ms.get("peak_bytes_in_use", 0) / 1e9, 2),
                   jax_reserved_gb=round(ms.get("pool_bytes", ms.get("bytes_reserved", 0)) / 1e9, 2))
    except Exception:  # noqa: BLE001 - a backend without statistics
        pass
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20).stdout
        out["process_gb"] = round(sum(int(x.split(",")[1]) for x in r.strip().splitlines()
                                      if x.strip() and int(x.split(",")[0]) == os.getpid()) / 1024, 2)
    except Exception:  # noqa: BLE001 - no nvidia-smi
        pass
    try:
        import sys
        if "warp" in sys.modules:
            import warp as wp
            out["warp_pool_gb"] = round(wp.get_mempool_used_mem_current("cuda:0") / 1e9, 2)
    except Exception:  # noqa: BLE001 - a Warp without pool statistics
        pass
    return out

"""Launcher for the frozen ranked_v22.py under python -I (r2 supplement, PREDECLARATION section 2; lead decision A).

Adds nothing to the scoring path. In one process it:
  1. sets OPENBLAS/OMP/MKL_NUM_THREADS = 1 before numpy is imported;
  2. sets its own priority to BELOW_NORMAL and reads it back (stops if the read-back differs);
  3. puts v2/ first on sys.path (under -I the script directory is not on it);
  4. runs v2/ranked_v22.py with runpy.run_path(run_name="__main__") once per invocation in the lane spec, in order;
  5. samples its own working set and the system's free RAM every 2 s; logs the peak per invocation and stops the
     process (exit 3) if the working set exceeds the lane cap or free RAM falls below the floor (lead decision A).

  python -I run_frozen.py LANE_SPEC.json MEMLOG.jsonl
Lane spec: {"lane": "1", "cap_gb": 3.0, "min_free_gb": 4.0, "invocations": [[argv...], ...]}
"""
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import ctypes            # noqa: E402
import ctypes.wintypes as wt  # noqa: E402
import json              # noqa: E402
import runpy             # noqa: E402
import threading         # noqa: E402
import time              # noqa: E402
from pathlib import Path  # noqa: E402

V2 = Path(__file__).resolve().parents[2]
SCRIPT = V2 / "ranked_v22.py"
BELOW_NORMAL = 0x4000
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)
k32.GetCurrentProcess.restype = wt.HANDLE
k32.SetPriorityClass.argtypes = [wt.HANDLE, wt.DWORD]
k32.SetPriorityClass.restype = wt.BOOL
k32.GetPriorityClass.argtypes = [wt.HANDLE]
k32.GetPriorityClass.restype = wt.DWORD
psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD]
psapi.GetProcessMemoryInfo.restype = wt.BOOL


class PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


class MSX(ctypes.Structure):
    _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem():
    p = PMC()
    p.cb = ctypes.sizeof(PMC)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    m = MSX()
    m.dwLength = ctypes.sizeof(MSX)
    k32.GlobalMemoryStatusEx(ctypes.byref(m))
    return p.WorkingSetSize / 2**30, p.PeakWorkingSetSize / 2**30, p.PagefileUsage / 2**30, m.ullAvailPhys / 2**30


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    log = open(sys.argv[2], "a")
    h = k32.GetCurrentProcess()
    k32.SetPriorityClass(h, BELOW_NORMAL)
    got = k32.GetPriorityClass(h)

    def w(o):
        o["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        o["lane"] = spec["lane"]
        log.write(json.dumps(o) + "\n")
        log.flush()
    w({"event": "start", "pid": os.getpid(), "priority_class": hex(got), "python": sys.version, "flags": sys.flags.isolated,
       "threads_env": {v: os.environ[v] for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}})
    if got != BELOW_NORMAL:
        w({"event": "stop", "reason": "priority read-back %s is not BELOW_NORMAL" % hex(got)})
        sys.exit(4)
    sys.path.insert(0, str(V2))
    state = {"inv": None, "ws_max": 0.0, "pf_max": 0.0, "free_min": 1e9}
    cap, floor = float(spec["cap_gb"]), float(spec["min_free_gb"])

    def watch():
        while True:
            ws, _, pf, free = mem()
            state["ws_max"] = max(state["ws_max"], ws)
            state["pf_max"] = max(state["pf_max"], pf)
            state["free_min"] = min(state["free_min"], free)
            if ws > cap or free < floor:
                w({"event": "stop", "reason": "working set %.2f GB > cap %.1f" % (ws, cap) if ws > cap else
                   "free RAM %.2f GB < floor %.1f" % (free, floor), "invocation": state["inv"]})
                log.close()
                os._exit(3)
            time.sleep(2)
    threading.Thread(target=watch, daemon=True).start()
    for i, argv in enumerate(spec["invocations"]):
        state.update(inv=i, ws_max=0.0, pf_max=0.0, free_min=1e9)
        w({"event": "invocation_start", "invocation": i, "argv": argv})
        t0 = time.time()
        sys.argv = [str(SCRIPT)] + argv
        runpy.run_path(str(SCRIPT), run_name="__main__")
        ws, peak, pf, free = mem()
        w({"event": "invocation_end", "invocation": i, "seconds": round(time.time() - t0, 1),
           "ws_max_sampled_gb": round(state["ws_max"], 3), "pagefile_max_sampled_gb": round(state["pf_max"], 3),
           "process_peak_ws_gb": round(peak, 3), "free_ram_min_gb": round(state["free_min"], 2)})
    w({"event": "end", "process_peak_ws_gb": round(mem()[1], 3)})


if __name__ == "__main__":
    main()

"""Glue for the 054m53x58y56_21 own-cell PSF refit (13 Dec 2026, instructed by Ops). No science code here.

Runs a committed, unchanged module (batch_cutouts, psf_cell_stars, score_wide's helpers via refit.py) under the
worker limits: OMP/MKL/OpenBLAS threads = 1, below-normal priority, a C: free-space floor before any network
module starts. Python is started with -I, so the experiment root and v2/ are put on sys.path here.

  python -I run.py <module> [args...]      module in {batch_cutouts, psf_cell_stars, refit}
"""
import os
import sys

for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import ctypes       # noqa: E402
import runpy        # noqa: E402
import shutil       # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[2]                       # experiments/roman-fullfield-lens-search
V2 = EXP / "v2"
MIN_FREE_GB = 22.0


def below_normal():
    if os.name == "nt":
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        k32.SetPriorityClass.restype = wintypes.BOOL
        ok = k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00004000)   # BELOW_NORMAL_PRIORITY_CLASS
        print("below-normal priority set: %s" % bool(ok), flush=True)


def main():
    below_normal()
    free = shutil.disk_usage("<DRIVE>\\").free / 1e9
    print("C: free %.1f GB" % free, flush=True)
    if free < MIN_FREE_GB:
        print("STOP: C: free space below %.0f GB" % MIN_FREE_GB, flush=True)
        sys.exit(9)
    mod = sys.argv[1]
    if mod not in ("batch_cutouts", "psf_cell_stars", "refit"):
        sys.exit("unknown module %s" % mod)
    for p in (str(HERE), str(V2), str(EXP)):
        if p not in sys.path:
            sys.path.insert(0, p)
    path = {"batch_cutouts": EXP / "batch_cutouts.py", "psf_cell_stars": V2 / "psf_cell_stars.py",
            "refit": HERE / "refit.py"}[mod]
    sys.argv = [str(path)] + sys.argv[2:]
    runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()

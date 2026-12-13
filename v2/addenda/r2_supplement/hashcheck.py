"""r2 supplement: sha256 of every input that must not change (PREDECLARATION section 7). Reads bytes only.
  python -I hashcheck.py OUT.json            (record)
  python -I hashcheck.py OUT.json --against BEFORE.json   (record, then compare; exit 1 on any difference)
"""
import hashlib
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[3]
S = Path(r"<HOME>/AppData/Local/Temp/claude/s/034032520600/scratchpad")
C14 = "x60y62 x61y59 x61y61 x61y65 x62y57 x62y61 x62y62 x62y63 x63y57 x63y58 x63y59 x63y60 x63y62 x63y64".split()
C4 = "x60y64 x62y64 x62y65 x63y56".split()
CTX = "x60y62 x61y59 x61y61 x61y65 x62y57 x62y63 x63y57 x63y58 x63y64".split()

files = [EXP / p for p in ("v2/ranked_v22.py", "v2/v2core.py", "v2/rescore.py", "cell.py", "field_controls.py", "recid.py",
                           "inventory/known-lenses.json", "inventory/1061-skycell-products.json",
                           "v2/results/ranked_v22_r2.json", "v2/results/ranked_v22_r2.md",
                           "v2/results/ranked_v22_r2_merged.jsonl", "v2/results/ranked_v22_r2_summary.md")]
files += [S / "search_v1" / ("search-054m53%s.json" % c) for c in C14]
files += [S / "search_mac3_refused" / ("search-054m53%s.json" % c) for c in C4]
files += [S / "v2work" / ("ctx_054m53%s.%s" % (c, e)) for c in CTX for e in ("json", "npz")]
out = {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(len(out), "files hashed")
if "--against" in sys.argv:
    before = json.loads(Path(sys.argv[sys.argv.index("--against") + 1]).read_text())
    diff = [k for k in set(before) | set(out) if before.get(k) != out.get(k)]
    print("differences:", len(diff), diff)
    sys.exit(1 if diff else 0)

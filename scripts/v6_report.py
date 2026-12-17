"""Summarise Phase 6 sampler runs: mean error (mHa) per start, pipeline and budget; mean NPE over bonds; max <S^2>."""
import json, sys
from collections import defaultdict
import numpy as np
res = json.load(open(sys.argv[1]))
acc = defaultdict(list); npe = defaultdict(lambda: defaultdict(dict)); s2 = defaultdict(list)
for x in res:
    for pipe, d in x["m"].items():
        for B, v in d.items():
            acc[(x["start"], pipe, B)].append(v["err"])
            npe[(x["start"], pipe, B)][x["draw"]][x["r"]] = v["err"]
            if "s2" in v: s2[(x["start"], B)].append(v["s2"])
starts = sorted({x["start"] for x in res}, key=lambda s: ["lucj","lucj0","lucj_asym","fci","fci0","te1","te3","uniform","hfsd"].index(s))
for pipe in ("sqd", "pt2", "no+hb+asci"):
    print(f"\n{pipe}: mean error mHa (n) | mean NPE over bonds | 80/160/240")
    for s in starts:
        cells = []
        for B in ("80", "160", "240"):
            e = acc[(s, pipe, B)]
            n = [max(v.values()) - min(v.values()) for v in npe[(s, pipe, B)].values() if len(v) > 1]
            cells.append(f"{np.mean(e):6.2f} ({len(e)}) npe {np.mean(n) if n else float('nan'):5.2f}")
        print(f"  {s:10s}", " | ".join(cells))
print("\nmax <S^2> of PT2 Ritz vectors per start at 80/240:",
      {s: (round(max(s2[(s,'80')]),5), round(max(s2[(s,'240')]),5)) for s in starts if s2[(s,'80')]})

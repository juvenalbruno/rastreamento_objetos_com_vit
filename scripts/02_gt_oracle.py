"""A partir do gt.txt gera:
  results/gt_selftest/<seq>.txt  o próprio GT como saída de rastreador (autoteste: deve dar 100)
  dets/gt_oracle/<seq>.txt       caixas do GT como detecções com score 1, sem ID (teto da associação, E0)

Só a classe 1 (embarcação); o distrator (classe 8) fica de fora, como faria um detector ideal.
"""
from __future__ import annotations

import numpy as np

import smd


def main():
    st, orc = smd.RESULTS / "gt_selftest", smd.DETS / "gt_oracle"
    st.mkdir(parents=True, exist_ok=True)
    orc.mkdir(parents=True, exist_ok=True)
    seqs = sorted(p.name for p in (smd.MOT / "SMD").iterdir() if p.is_dir() and not p.name.startswith("."))
    for s in seqs:
        g = np.loadtxt(smd.MOT / "SMD" / s / "gt" / "gt.txt", delimiter=",", ndmin=2)
        g = g[g[:, 7] == 1]
        with open(st / f"{s}.txt", "w") as a, open(orc / f"{s}.txt", "w") as b:
            for f, i, x, y, w, h, *_ in g:
                a.write(f"{int(f)},{int(i)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1,-1,-1,-1\n")
                b.write(f"{int(f)},-1,{x:.2f},{y:.2f},{w:.2f},{h:.2f},1.0000,-1,-1,-1\n")
    print(f"{len(seqs)} sequências -> {st} e {orc}")


if __name__ == "__main__":
    main()

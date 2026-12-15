"""Prototype: SMD *_TrackGT.mat -> MOTChallenge gt.txt (frame,id,x,y,w,h,conf,class,vis)."""
import sys
import numpy as np
from scipy.io import loadmat
src, dst = sys.argv[1], sys.argv[2]
T = loadmat(src)["Track"][0]
lines = []
for o in range(len(T)):
    BB = np.atleast_2d(T[o]["BB"]).astype(float)
    cls = np.ravel(T[o]["Object"]).astype(int)
    for f in range(BB.shape[0]):
        r = BB[f]
        if np.all(r == 0) or np.all(r == -1):
            continue  # 0 = antes de aparecer, -1 = depois de sumir
        c = int(cls[f]) if f < len(cls) else -1
        lines.append((f + 1, o + 1, r[0], r[1], r[2], r[3], 1, c, 1.0))
lines.sort()
with open(dst, "w") as fh:
    for l in lines:
        fh.write("%d,%d,%.2f,%.2f,%.2f,%.2f,%d,%d,%.1f\n" % l)
print(len(lines), "linhas;", len(T), "IDs")

"""Figura de exemplo do rastreamento: dois quadros do mesmo vídeo com as caixas e os IDs do rastreador.

Uso:
  python 10_exemplo_visual.py --run rfdetr_m_ft__botsort__calibrada --seq MVI_1582_VIS --frames 63 303
Saída: reports/figs/exemplo_rastreio.jpg
"""
from __future__ import annotations

import argparse
import colorsys

import cv2
import numpy as np

import smd


def color(tid: int):
    h = (tid * 0.61803) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="rfdetr_m_ft__botsort__calibrada")
    ap.add_argument("--seq", default="MVI_1582_VIS")
    ap.add_argument("--frames", type=int, nargs="+", default=[63, 303])
    ap.add_argument("--out", default=str(smd.ROOT / "reports" / "figs" / "exemplo_rastreio.jpg"))
    a = ap.parse_args()

    R = np.loadtxt(smd.ROOT / "results" / a.run / f"{a.seq}.txt", delimiter=",", ndmin=2)
    cap = cv2.VideoCapture(str(smd.all_videos()[a.seq]))
    tiles = []
    for f in a.frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1)
        ok, img = cap.read()
        assert ok, f"quadro {f} não lido"
        for _, tid, x, y, w, h, *_ in R[R[:, 0] == f]:
            c = color(int(tid))
            p1, p2 = (int(x), int(y)), (int(x + w), int(y + h))
            cv2.rectangle(img, p1, p2, c, 3)
            label = f"{int(tid)}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
            ty = max(int(y) - 8, th + 8)
            cv2.rectangle(img, (int(x), ty - th - 8), (int(x) + tw + 10, ty + 4), c, -1)
            cv2.putText(img, label, (int(x) + 5, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (20, 20, 20), 3, cv2.LINE_AA)
        img = cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA)
        tiles.append(img)
    cap.release()
    gap = np.full((720, 16, 3), 245, np.uint8)
    out = tiles[0]
    for t in tiles[1:]:
        out = np.hstack([out, gap, t])
    cv2.imwrite(a.out, out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(a.out, out.shape)


if __name__ == "__main__":
    main()

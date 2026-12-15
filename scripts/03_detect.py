"""Roda o RF-DETR (backbone DINOv2 ViT) quadro a quadro e grava o cache de detecções.

Uso:
  python 03_detect.py --name rfdetr_m_zs                          # zero-shot, pesos COCO, 576x576
  python 03_detect.py --name rfdetr_m_zs_1024 --shape 576 1024      # zero-shot, mantendo 16:9
  python 03_detect.py --name rfdetr_m_ft --weights caminho.pth      # ajustado ao SMD

Saída:
  dets/<name>/<seq>.txt   frame,-1,x,y,w,h,score,classe,-1,-1   (todas as classes, score >= --threshold)
  metrics/fps_detector.csv  ms/quadro só do predict (sem decodificação), por sequência

A classe gravada é o id COCO do modelo (9 = boat) ou o id do modelo ajustado. O filtro de classe é feito
depois, no rastreamento, para poder testar filtros diferentes sem rodar o detector de novo.
"""
from __future__ import annotations

import argparse
import csv
import time
import warnings

warnings.filterwarnings("ignore")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import smd  # noqa: E402

MODELS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}


def sync():
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="medium", choices=MODELS)
    ap.add_argument("--weights", default=None, help="checkpoint ajustado (.pth)")
    ap.add_argument("--shape", type=int, nargs=2, default=None, metavar=("H", "W"))
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--splits", nargs="+", default=["val", "testfull", "onboard"])
    ap.add_argument("--seqs", nargs="+", default=None, help="sobrepõe --splits")
    a = ap.parse_args()

    import rfdetr
    kw = {"pretrain_weights": a.weights} if a.weights else {}
    model = getattr(rfdetr, MODELS[a.model])(**kw)
    pkw = {"shape": tuple(a.shape)} if a.shape else {}

    seqs = a.seqs or list(dict.fromkeys(s for sp in a.splits for s in smd.SPLITS[sp]))
    out_dir = smd.DETS / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    vids = smd.all_videos()
    fps_csv = smd.METRICS / "fps_detector.csv"
    smd.METRICS.mkdir(exist_ok=True)

    for k, s in enumerate(seqs, 1):
        out = out_dir / f"{s}.txt"
        if out.exists():
            print(f"[{k}/{len(seqs)}] {s}: já existe, pulando", flush=True)
            continue
        n = smd.seq_length(s)
        cap = cv2.VideoCapture(str(vids[s]))
        tmp = out.with_suffix(".part")
        times = []
        with open(tmp, "w") as fh:
            for f in range(1, n + 1):
                ok, bgr = cap.read()
                if not ok:
                    print(f"  aviso: {s} terminou no quadro {f - 1} de {n}", flush=True)
                    break
                rgb = np.ascontiguousarray(bgr[:, :, ::-1])
                sync()
                t0 = time.perf_counter()
                d = model.predict(rgb, threshold=a.threshold, include_source_image=False, **pkw)
                sync()
                times.append(time.perf_counter() - t0)
                for (x1, y1, x2, y2), sc, c in zip(d.xyxy, d.confidence, d.class_id):
                    fh.write(f"{f},-1,{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{sc:.4f},{int(c)},-1,-1\n")
        cap.release()
        tmp.rename(out)
        ms = 1000 * np.array(times[10:] or times)  # descarta aquecimento
        print(f"[{k}/{len(seqs)}] {s}: {len(times)} quadros, {ms.mean():.0f} ms/quadro "
              f"({1000 / ms.mean():.1f} FPS)", flush=True)
        new = not fps_csv.exists()
        with open(fps_csv, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["det", "seq", "device", "shape", "frames", "ms_mean", "ms_p50", "ms_p95", "fps"])
            w.writerow([a.name, s, "mps" if torch.backends.mps.is_available() else "cpu",
                        "x".join(map(str, a.shape)) if a.shape else "default", len(times),
                        f"{ms.mean():.1f}", f"{np.percentile(ms, 50):.1f}", f"{np.percentile(ms, 95):.1f}",
                        f"{1000 / ms.mean():.2f}"])


if __name__ == "__main__":
    main()

"""mAP do detector nas imagens de validação do COCO (171 quadros dos 3 vídeos de val), com um avaliador único.

Serve para pôr na mesma régua o zero-shot e os checkpoints do fine-tuning (curva "quanto treino x resultado").
O avaliador é o pycocotools (COCO padrão: mAP50-95, mAP50, mAP75, AR@100), sempre com classe única "vessel".

Uso:
  python 08_map_val.py --name zero_shot --classes 9                       # pesos COCO, só "boat"
  python 08_map_val.py --name ft_s20_ep2 --weights ~/vit_train/runs/rfdetr_m_ft_s20/checkpoint_best_total.pth \
      --seen 1304

Saída: uma linha por modelo em metrics/map_val.csv (substitui a linha de mesmo --name).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402

import smd  # noqa: E402

MODELS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}
COLS = ["name", "weights", "imgs_seen", "mAP50_95", "mAP50", "mAP75", "AR100", "mAP_small", "mAP_medium",
        "mAP_large", "n_imgs", "n_gt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="medium", choices=MODELS)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--classes", type=int, nargs="*", default=None, help="ids a manter (zero-shot: 9 = boat)")
    ap.add_argument("--seen", type=int, default=0, help="imagens de treino vistas (eixo x da curva)")
    ap.add_argument("--valid", default=str(Path.home() / "vit_train/smd_coco_s20/valid"))
    ap.add_argument("--threshold", type=float, default=0.001)
    a = ap.parse_args()

    valid = Path(a.valid).expanduser()
    ann = json.loads((valid / "_annotations.coco.json").read_text())
    ann.setdefault("info", {})
    ann.setdefault("licenses", [])
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = ann
        gt.createIndex()

    import rfdetr
    kw = {"pretrain_weights": str(Path(a.weights).expanduser())} if a.weights else {}
    model = getattr(rfdetr, MODELS[a.model])(**kw)

    res, t0 = [], time.time()
    for im in ann["images"]:
        rgb = np.asarray(Image.open(valid / im["file_name"]).convert("RGB"))
        d = model.predict(rgb, threshold=a.threshold, include_source_image=False)
        for (x1, y1, x2, y2), sc, c in zip(d.xyxy, d.confidence, d.class_id):
            if a.classes is not None and int(c) not in a.classes:
                continue
            res.append({"image_id": im["id"], "category_id": 1, "score": float(sc),
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]})
    print(f"{len(ann['images'])} imagens em {time.time() - t0:.0f}s, {len(res)} detecções", flush=True)

    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(res) if res else COCO()
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
    ev.summarize()
    s = ev.stats  # [AP, AP50, AP75, APs, APm, APl, AR1, AR10, AR100, ARs, ARm, ARl]
    row = {"name": a.name, "weights": a.weights or "coco", "imgs_seen": a.seen,
           "mAP50_95": f"{s[0]:.4f}", "mAP50": f"{s[1]:.4f}", "mAP75": f"{s[2]:.4f}", "AR100": f"{s[8]:.4f}",
           "mAP_small": f"{s[3]:.4f}", "mAP_medium": f"{s[4]:.4f}", "mAP_large": f"{s[5]:.4f}",
           "n_imgs": len(ann["images"]), "n_gt": len(ann["annotations"])}

    out = smd.METRICS / "map_val.csv"
    smd.METRICS.mkdir(exist_ok=True)
    rows = [r for r in csv.DictReader(open(out))] if out.exists() else []
    rows = [r for r in rows if r["name"] != a.name] + [row]
    rows.sort(key=lambda r: int(r["imgs_seen"]))
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"{a.name}: mAP50-95 {s[0]:.3f}  mAP50 {s[1]:.3f}  AR100 {s[8]:.3f}  -> {out}")


if __name__ == "__main__":
    main()

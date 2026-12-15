"""Monta o dataset de detecção (COCO, classe única "vessel") para o fine-tuning do RF-DETR.

Fonte: *_ObjectGT.mat (mais completo que o TrackGT: inclui caixas sem trilha).
  - treino: vídeos VIS fora de val/teste/On-board (split de Moosbauer), 1 de cada --stride quadros
  - valid:  vídeos de validação, mesmo passo
  - test:   cópia de valid (o rfdetr pode exigir a pasta; o teste de verdade é o rastreamento)
Classes 1–7 e 10 viram "vessel"; 8 (pessoa) e 9 (pássaro/avião) e Object==0 são descartadas.

Saída: data/smd_coco/{train,valid,test}/_annotations.coco.json + JPGs 1920x1080
"""
from __future__ import annotations

import argparse
import json
import shutil

import cv2
import numpy as np
from scipy.io import loadmat

import smd

OUT = smd.DATA / "smd_coco"
KEEP = {1, 2, 3, 4, 5, 6, 7, 10}


def objectgt(seq):
    p = [x for x in smd.SMD.glob(f"VIS_*/VIS_*/ObjectGT/{seq}_ObjectGT.mat") if not x.name.startswith("._")]
    return loadmat(p[0])["structXML"][0]


def build(split, seqs, stride):
    d = OUT / split
    d.mkdir(parents=True, exist_ok=True)
    images, anns = [], []
    vids = smd.all_videos()
    for s in seqs:
        S = objectgt(s)
        cap = cv2.VideoCapture(str(vids[s]))
        n = min(len(S), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        for f0 in range(0, n, stride):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            ok, im = cap.read()
            if not ok:
                break
            e = S[f0]
            BB = np.atleast_2d(e["BB"]).astype(float) if np.size(e["BB"]) else np.zeros((0, 4))
            obj = np.ravel(e["Object"]).astype(int) if np.size(e["Object"]) else np.zeros(0, int)
            boxes = []
            for (x, y, w, h), c in zip(BB, obj):
                if c not in KEEP or np.any(np.isnan([x, y, w, h])):
                    continue
                x1, y1 = max(0.0, x), max(0.0, y)
                x2, y2 = min(float(smd.W), x + w), min(float(smd.H), y + h)
                if x2 - x1 > 1 and y2 - y1 > 1:
                    boxes.append([x1, y1, x2 - x1, y2 - y1])
            name = f"{s}_{f0 + 1:05d}.jpg"
            cv2.imwrite(str(d / name), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            iid = len(images)
            images.append({"id": iid, "file_name": name, "width": smd.W, "height": smd.H})
            for b in boxes:
                anns.append({"id": len(anns), "image_id": iid, "category_id": 1, "bbox": [round(v, 2) for v in b],
                             "area": round(b[2] * b[3], 2), "iscrowd": 0})
        cap.release()
        print(f"  {split}: {s} ok ({len(images)} imagens, {len(anns)} caixas até aqui)", flush=True)
    coco = {"images": images, "annotations": anns,
            "categories": [{"id": 1, "name": "vessel", "supercategory": "vessel"}]}
    (d / "_annotations.coco.json").write_text(json.dumps(coco))
    return len(images), len(anns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=10)
    a = ap.parse_args()
    print("train", build("train", smd.train_seqs(), a.stride))
    print("valid", build("valid", smd.VAL, a.stride))
    if (OUT / "test").exists():
        shutil.rmtree(OUT / "test")
    shutil.copytree(OUT / "valid", OUT / "test", ignore=shutil.ignore_patterns("._*"))
    print("test = cópia de valid")


if __name__ == "__main__":
    main()

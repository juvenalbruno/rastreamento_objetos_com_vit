"""Gera um subconjunto mais leve do COCO de treino (1 de cada N quadros), usando hardlinks.

Usado no treino curto: o treino passa a ter 1 de cada 20 quadros, e a validação fica igual (1 de cada 10).

Uso:
  python 02b_subset_coco.py --src ~/vit_train/smd_coco --dst ~/vit_train/smd_coco_s20 --every 20

O `--every` vale sobre o número do quadro no nome do arquivo (<video>_<quadro>.jpg, quadros 1, 1+N, 1+2N, ...),
então precisa ser múltiplo do stride do 02_build_coco (10). Os JPGs não são copiados: são hardlinks
(src e dst precisam estar no mesmo disco). `test/` é uma cópia de `valid/`, como no original.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def subset(src: Path, dst: Path, every: int | None):
    a = json.loads((src / "_annotations.coco.json").read_text())
    if every:
        keep = {i["id"] for i in a["images"] if (int(Path(i["file_name"]).stem.rsplit("_", 1)[1]) - 1) % every == 0}
    else:
        keep = {i["id"] for i in a["images"]}
    imgs = [i for i in a["images"] if i["id"] in keep]
    anns = [x for x in a["annotations"] if x["image_id"] in keep]
    dst.mkdir(parents=True, exist_ok=True)
    for i in imgs:
        t = dst / i["file_name"]
        if not t.exists():
            os.link(src / i["file_name"], t)
    (dst / "_annotations.coco.json").write_text(json.dumps({**a, "images": imgs, "annotations": anns}))
    return len(imgs), len(anns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--every", type=int, default=20)
    a = ap.parse_args()
    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    print("train", subset(src / "train", dst / "train", a.every))
    print("valid", subset(src / "valid", dst / "valid", None))
    if (dst / "test").exists():
        shutil.rmtree(dst / "test")
    shutil.copytree(dst / "valid", dst / "test", copy_function=os.link)
    print("test = cópia de valid")


if __name__ == "__main__":
    main()

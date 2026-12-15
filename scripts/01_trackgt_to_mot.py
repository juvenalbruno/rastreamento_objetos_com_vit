"""SMD *_TrackGT.mat -> MOTChallenge (gt.txt + seqinfo.ini) para todos os vídeos VIS com GT.

Saída:
  data/mot/SMD/<seq>/gt/gt.txt      frame,id,x,y,w,h,conf,classe,vis  (classe 1 = embarcação, 8 = distrator)
  data/mot/SMD/<seq>/seqinfo.ini
  data/mot/seqmaps/{train,val,test,testfull,onboard}.txt
  metrics/gt_stats.csv              contagens por sequência

Regras (ver docs/pesquisa/proposta_viabilidade.md, seções 1.5 e 1.6):
  - id = índice do objeto no struct Track; frame = linha + 1
  - BB == 0 (antes de aparecer) ou == -1 (depois de sumir) é descartado
  - caixas recortadas a 1920x1080; descartadas se w ou h <= 1
  - classe por trilha = classe SMD majoritária; 9 (pássaro/avião) e 8 (pessoa) -> 8 (distrator), resto -> 1
  - seqLength = min(linhas do TrackGT, quadros do vídeo)
"""
from __future__ import annotations

import csv
from collections import Counter

import cv2
import numpy as np
from scipy.io import loadmat

import smd


def video_frames(path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def convert(seq: str, mat_path, video_path) -> dict:
    T = loadmat(mat_path)["Track"][0]
    n_gt = max(np.atleast_2d(t["BB"]).shape[0] for t in T)
    n_vid = video_frames(video_path)
    seq_len = min(n_gt, n_vid)

    rows, cls_count, dropped = [], Counter(), 0
    for o, t in enumerate(T):
        BB = np.atleast_2d(t["BB"]).astype(float)
        obj = np.ravel(t["Object"]).astype(int)
        valid = [c for c in obj if c > 0]
        major = Counter(valid).most_common(1)[0][0] if valid else 10
        mot_cls = 8 if major in smd.DISTRACTOR_SMD else 1
        cls_count[smd.SMD_CLASSES.get(major, str(major))] += 1
        for f in range(min(BB.shape[0], seq_len)):
            x, y, w, h = BB[f]
            if np.all(BB[f] == 0) or np.all(BB[f] == -1) or np.any(np.isnan(BB[f])):
                continue
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(float(smd.W), x + w), min(float(smd.H), y + h)
            if x2 - x1 <= 1 or y2 - y1 <= 1:
                dropped += 1
                continue
            rows.append((f + 1, o + 1, x1, y1, x2 - x1, y2 - y1, 1, mot_cls, 1.0))
    rows.sort()

    out = smd.MOT / "SMD" / seq
    (out / "gt").mkdir(parents=True, exist_ok=True)
    with open(out / "gt" / "gt.txt", "w") as fh:
        for r in rows:
            fh.write("%d,%d,%.2f,%.2f,%.2f,%.2f,%d,%d,%.1f\n" % r)
    (out / "seqinfo.ini").write_text(
        "[Sequence]\n"
        f"name={seq}\nimDir=img1\nframeRate={smd.FPS}\nseqLength={seq_len}\n"
        f"imWidth={smd.W}\nimHeight={smd.H}\nimExt=.jpg\n"
    )
    ids = {r[1] for r in rows if r[7] == 1}
    return {
        "seq": seq, "frames_trackgt": n_gt, "frames_video": n_vid, "seqLength": seq_len,
        "ids_vessel": len(ids), "ids_distractor": len({r[1] for r in rows if r[7] == 8}),
        "boxes_vessel": sum(r[7] == 1 for r in rows), "boxes_distractor": sum(r[7] == 8 for r in rows),
        "boxes_dropped_clip": dropped,
        "classes": ";".join(f"{k}:{v}" for k, v in sorted(cls_count.items())),
    }


def main():
    gts, vids = smd.all_trackgt(), smd.all_videos()
    missing = sorted(set(gts) - set(vids))
    assert not missing, f"TrackGT sem vídeo: {missing}"
    stats = [convert(s, gts[s], vids[s]) for s in sorted(gts)]

    smd.SEQMAPS.mkdir(parents=True, exist_ok=True)
    splits = dict(smd.SPLITS, train=smd.train_seqs())
    for name, seqs in splits.items():
        (smd.SEQMAPS / f"{name}.txt").write_text("name\n" + "\n".join(seqs) + "\n")

    smd.METRICS.mkdir(exist_ok=True)
    with open(smd.METRICS / "gt_stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats[0]) + ["split"])
        w.writeheader()
        for s in stats:
            tag = [k for k, v in splits.items() if s["seq"] in v]
            w.writerow(dict(s, split="|".join(tag)))

    by = {s["seq"]: s for s in stats}
    print(f"{len(stats)} sequências convertidas")
    for name, seqs in splits.items():
        print(f"{name:9s} vídeos={len(seqs):2d} quadros={sum(by[s]['seqLength'] for s in seqs):6d} "
              f"IDs={sum(by[s]['ids_vessel'] for s in seqs):4d} caixas={sum(by[s]['boxes_vessel'] for s in seqs):6d} "
              f"distrator={sum(by[s]['boxes_distractor'] for s in seqs):5d}")
    odd = [s for s in stats if s["frames_trackgt"] != s["frames_video"]]
    for s in odd:
        print(f"  aviso: {s['seq']} TrackGT={s['frames_trackgt']} vídeo={s['frames_video']} -> seqLength={s['seqLength']}")


if __name__ == "__main__":
    main()

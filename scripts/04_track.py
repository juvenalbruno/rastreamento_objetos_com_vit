"""Roda SORT / ByteTrack / BoT-SORT sobre um cache de detecções e avalia.

Uso:
  python 04_track.py --det rfdetr_m_zs --classes 9 --split test
  python 04_track.py --det gt_oracle --split val test onboard --trackers sort bytetrack botsort botsort_cmc
  python 04_track.py --det rfdetr_m_zs --classes 9 --split val --cfg-name cal_t03 --set high=0.3

Saída:
  results/<det>__<trk>__<cfg>/<seq>.txt   frame,id,x,y,w,h,conf,-1,-1,-1
  metrics/...                             via 05_eval.py (summary.csv)
  metrics/fps_tracker.csv                 tempo só do update() (CPU do M1)

Configs "artigo" (seção 5.3 da proposta): parâmetros dos artigos originais, ajustados ao pacote trackers.
Atalhos de --set: high=τ_alto (ativação = τ_alto + 0,1), buffer=quadros de memória, min_score=piso das detecções.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import time
import warnings

warnings.filterwarnings("ignore")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import supervision as sv  # noqa: E402
from trackers import BoTSORTTracker, ByteTrackTracker, SORTTracker  # noqa: E402

import smd  # noqa: E402

evaluate = importlib.import_module("05_eval").evaluate

# min_score: piso aplicado às detecções antes do rastreador.
ARTIGO = {
    # SORT original: detecções filtradas (score >= 0,5), max_age=1, min_hits=3, IoU >= 0,3.
    "sort": dict(min_score=0.5, cls=SORTTracker,
                 kw=dict(lost_track_buffer=1, minimum_consecutive_frames=3, minimum_iou_threshold=0.3,
                         track_activation_threshold=0.5)),
    # ByteTrack original: piso 0,1; τ_alto 0,6; nova trilha > 0,7; match_thresh 0,8 (IoU >= 0,2); buffer 30.
    "bytetrack": dict(min_score=0.1, cls=ByteTrackTracker,
                      kw=dict(high_conf_det_threshold=0.6, track_activation_threshold=0.7, lost_track_buffer=30,
                              minimum_iou_threshold=0.2, minimum_consecutive_frames=2)),
    # BoT-SORT original: mesmos limiares do ByteTrack, Kalman xywh; com e sem CMC (fluxo óptico esparso).
    "botsort": dict(min_score=0.1, cls=BoTSORTTracker,
                    kw=dict(high_conf_det_threshold=0.6, track_activation_threshold=0.7, lost_track_buffer=30,
                            enable_cmc=False)),
    "botsort_cmc": dict(min_score=0.1, cls=BoTSORTTracker,
                        kw=dict(high_conf_det_threshold=0.6, track_activation_threshold=0.7, lost_track_buffer=30,
                                enable_cmc=True, cmc_method="sparseOptFlow", cmc_downscale=2)),
}


def build(trk: str, overrides: dict):
    spec = ARTIGO[trk]
    kw, min_score = dict(spec["kw"]), spec["min_score"]
    for k, v in overrides.items():
        if k == "high":
            if trk == "sort":  # no SORT o único limiar é o filtro de entrada
                min_score = v
                kw["track_activation_threshold"] = v
            else:
                kw["high_conf_det_threshold"] = v
                kw["track_activation_threshold"] = min(v + 0.1, 0.99)
        elif k == "buffer":
            kw["lost_track_buffer"] = int(v)
        elif k == "min_score":
            min_score = v
        else:
            kw[k] = v
    return spec["cls"], kw, min_score


def load_dets(path, classes):
    if not path.exists() or path.stat().st_size == 0:
        return np.zeros((0, 10))
    D = np.loadtxt(path, delimiter=",", ndmin=2)
    if classes is not None:
        D = D[np.isin(D[:, 7].astype(int), classes)]
    return D


def track_seq(seq, D, trk_cls, kw, min_score, need_frames, out_path):
    D = D[D[:, 6] >= min_score]
    D = D[np.argsort(D[:, 0], kind="stable")]
    n = smd.seq_length(seq)
    starts = np.searchsorted(D[:, 0], np.arange(1, n + 2))
    tracker = trk_cls(frame_rate=smd.FPS, **kw)
    cap = cv2.VideoCapture(str(smd.all_videos()[seq])) if need_frames else None
    t_upd, rows = 0.0, []
    for f in range(1, n + 1):
        frame = None
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                frame = None
        d = D[starts[f - 1]:starts[f]]
        dets = sv.Detections(xyxy=np.c_[d[:, 2], d[:, 3], d[:, 2] + d[:, 4], d[:, 3] + d[:, 5]].astype(np.float32),
                             confidence=d[:, 6].astype(np.float32), class_id=np.zeros(len(d), int))
        t0 = time.perf_counter()
        out = tracker.update(dets, frame=frame) if need_frames else tracker.update(dets)
        t_upd += time.perf_counter() - t0
        if out.tracker_id is None:
            continue
        conf = out.confidence if out.confidence is not None else np.ones(len(out))
        for (x1, y1, x2, y2), tid, c in zip(out.xyxy, out.tracker_id, conf):
            if tid >= 0:
                rows.append(f"{f},{int(tid) + 1},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{c:.4f},-1,-1,-1\n")
    if cap is not None:
        cap.release()
    out_path.write_text("".join(rows))
    return n, t_upd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--classes", type=int, nargs="*", default=None, help="ids de classe a manter (zero-shot: 9)")
    ap.add_argument("--split", nargs="+", default=["test"])
    ap.add_argument("--trackers", nargs="+", default=list(ARTIGO))
    ap.add_argument("--cfg-name", default="artigo")
    ap.add_argument("--set", nargs="*", default=[], help="chave=valor (high, buffer, min_score ou kwarg)")
    ap.add_argument("--threshold", type=float, nargs="+", default=[0.5], help="IoU(s) da avaliação")
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    overrides = {k: (float(v) if v.replace(".", "", 1).lstrip("-").isdigit() else
                     {"true": True, "false": False}.get(v.lower(), v))
                 for k, v in (s.split("=", 1) for s in a.set)}

    seqs = list(dict.fromkeys(s for sp in a.split for s in smd.SPLITS[sp]))
    fps_csv = smd.METRICS / "fps_tracker.csv"
    smd.METRICS.mkdir(exist_ok=True)
    for trk in a.trackers:
        cls, kw, min_score = build(trk, overrides)
        need_frames = bool(kw.get("enable_cmc")) or kw.get("reid_model") is not None
        run = f"{a.det}__{trk}__{a.cfg_name}"
        rdir = smd.RESULTS / run
        rdir.mkdir(parents=True, exist_ok=True)
        tot_f, tot_t = 0, 0.0
        for s in seqs:
            D = load_dets(smd.DETS / a.det / f"{s}.txt", a.classes)
            n, t = track_seq(s, D, cls, kw, min_score, need_frames, rdir / f"{s}.txt")
            tot_f, tot_t = tot_f + n, tot_t + t
        new = not fps_csv.exists()
        with open(fps_csv, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["run", "splits", "frames", "seconds_update", "fps"])
            w.writerow([run, "+".join(a.split), tot_f, f"{tot_t:.2f}", f"{tot_f / max(tot_t, 1e-9):.1f}"])
        if a.no_eval:
            print(f"{run}: {tot_f} quadros, {tot_f / max(tot_t, 1e-9):.0f} FPS (update)")
            continue
        for sp in a.split:
            for thr in a.threshold:
                g = evaluate(rdir, sp, thr)["aggregate"]
                print(f"{run:42s} {sp:8s} IoU{thr:.1f}  HOTA {100 * g['HOTA']:5.1f}  DetA {100 * g['DetA']:5.1f}  "
                      f"AssA {100 * g['AssA']:5.1f}  MOTA {100 * g['MOTA']:6.1f}  IDF1 {100 * g['IDF1']:5.1f}  "
                      f"IDSW {g['IDSW']:4d}  FP {g['CLR_FP']:6d}  FN {g['CLR_FN']:6d}", flush=True)
        print(f"  {run}: {tot_f} quadros, rastreador a {tot_f / max(tot_t, 1e-9):.0f} FPS (só update)", flush=True)


if __name__ == "__main__":
    main()

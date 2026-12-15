"""Calibração dos limiares na VALIDAÇÃO (E3a) e congelamento da config "calibrada".

Para cada rastreador varre τ (SORT: filtro de entrada; ByteTrack/BoT-SORT: τ_alto, com ativação = τ_alto + 0,1)
e o buffer de trilhas perdidas; escolhe o maior HOTA na validação. Nada do teste é usado aqui.

Uso:
  python 06_calibrate.py --det rfdetr_m_zs --classes 9
Saída:
  metrics/calib__<det>.csv          uma linha por (rastreador, τ, buffer) com HOTA/IDF1/MOTA na validação
  configs/calibrada__<det>.json     melhor (τ, buffer) por rastreador
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json

import smd

T = importlib.import_module("04_track")
evaluate = importlib.import_module("05_eval").evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--classes", type=int, nargs="*", default=None)
    ap.add_argument("--trackers", nargs="+", default=["sort", "bytetrack", "botsort", "botsort_cmc"])
    ap.add_argument("--taus", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--buffers", type=int, nargs="+", default=[30, 60])
    a = ap.parse_args()

    seqs = smd.SPLITS["val"]
    dets = {s: T.load_dets(smd.DETS / a.det / f"{s}.txt", a.classes) for s in seqs}
    rows, best = [], {}
    for trk in a.trackers:
        buffers = [1, 30] if trk == "sort" else a.buffers
        for buf in buffers:
            for tau in a.taus:
                over = {"high": tau, "buffer": buf}
                if trk != "sort":
                    over["min_score"] = min(0.1, tau)  # piso do segundo estágio nunca acima de τ_alto
                cls, kw, min_score = T.build(trk, over)
                need_frames = bool(kw.get("enable_cmc"))
                rdir = smd.RESULTS / "_calib" / f"{a.det}__{trk}__t{tau:.2f}_b{buf}"
                rdir.mkdir(parents=True, exist_ok=True)
                for s in seqs:
                    T.track_seq(s, dets[s], cls, kw, min_score, need_frames, rdir / f"{s}.txt")
                g = evaluate(rdir, "val", 0.5, write=False)["aggregate"]
                r = {"tracker": trk, "tau": tau, "buffer": buf, "HOTA": g["HOTA"], "DetA": g["DetA"],
                     "AssA": g["AssA"], "MOTA": g["MOTA"], "IDF1": g["IDF1"], "IDSW": g["IDSW"]}
                rows.append(r)
                print(f"{trk:12s} τ={tau:.2f} buf={buf:3d}  HOTA {100 * r['HOTA']:5.1f}  MOTA {100 * r['MOTA']:6.1f}  "
                      f"IDF1 {100 * r['IDF1']:5.1f}  IDSW {r['IDSW']}", flush=True)
                if trk not in best or r["HOTA"] > best[trk]["HOTA"]:
                    best[trk] = r
    smd.METRICS.mkdir(exist_ok=True)
    with open(smd.METRICS / f"calib__{a.det}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cfg_dir = smd.ROOT / "configs"
    cfg_dir.mkdir(exist_ok=True)
    (cfg_dir / f"calibrada__{a.det}.json").write_text(json.dumps(best, indent=2))
    print("\nMelhor na validação:")
    for trk, r in best.items():
        print(f"  {trk:12s} τ={r['tau']:.2f} buffer={r['buffer']}  HOTA {100 * r['HOTA']:.1f}")


if __name__ == "__main__":
    main()

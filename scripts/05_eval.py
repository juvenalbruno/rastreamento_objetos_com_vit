"""Avalia uma pasta de resultados MOT contra o GT de um split (HOTA, CLEAR, Identity).

Uso:
  python 05_eval.py results/<nome> --split test [--threshold 0.5]

Saída:
  metrics/<nome>__<split>__iou<thr>.json   métricas por sequência + agregado (formato do trackers)
  metrics/summary.csv                      uma linha agregada por (nome, split, limiar), substituída se repetida
"""
from __future__ import annotations

import argparse
import csv
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*beta.*")

from trackers.eval import evaluate_mot_sequences  # noqa: E402

import smd  # noqa: E402

COLS = ["HOTA", "DetA", "AssA", "LocA", "MOTA", "MOTP", "IDF1", "IDSW", "CLR_FP", "CLR_FN",
        "MT", "ML", "Frag", "IDP", "IDR"]


def flat(seq_result) -> dict:
    """Achata o SequenceResult (CLEAR/HOTA/Identity) num dicionário de escalares."""
    d = seq_result.to_dict() if hasattr(seq_result, "to_dict") else dict(seq_result)
    out = {}
    for fam in ("CLEAR", "HOTA", "Identity"):
        for k, v in (d.get(fam) or {}).items():
            if isinstance(v, (int, float)):
                out[k] = v
    return out


def evaluate(res_dir: Path, split: str, threshold: float = 0.5, write: bool = True) -> dict:
    seqmap = smd.SEQMAPS / f"{split}.txt"
    r = evaluate_mot_sequences(gt_dir=smd.MOT / "SMD", tracker_dir=res_dir, seqmap=seqmap,
                               metrics=["CLEAR", "HOTA", "Identity"], threshold=threshold)
    agg = flat(r.aggregate)
    if write:
        smd.METRICS.mkdir(exist_ok=True)
        tag = f"{res_dir.name}__{split}__iou{int(round(threshold * 100))}"
        r.save(smd.METRICS / f"{tag}.json")
        summary = smd.METRICS / "summary.csv"
        rows = []
        if summary.exists():
            with open(summary) as fh:
                rows = [x for x in csv.DictReader(fh)
                        if (x["run"], x["split"], x["iou"]) != (res_dir.name, split, f"{threshold:g}")]
        rows.append({"run": res_dir.name, "split": split, "iou": f"{threshold:g}",
                     **{c: f"{agg.get(c, float('nan')):.4f}" if isinstance(agg.get(c), float)
                        else agg.get(c, "") for c in COLS}})
        with open(summary, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["run", "split", "iou"] + COLS)
            w.writeheader()
            w.writerows(rows)
    return {"aggregate": agg, "per_seq": {s: flat(v) for s, v in r.sequences.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--per-seq", action="store_true")
    a = ap.parse_args()
    out = evaluate(a.results, a.split, a.threshold)
    g = out["aggregate"]
    pct = lambda k: 100 * g.get(k, float("nan"))  # noqa: E731
    print(f"{a.results.name} [{a.split}, IoU {a.threshold}]  HOTA {pct('HOTA'):.1f}  DetA {pct('DetA'):.1f}  "
          f"AssA {pct('AssA'):.1f}  MOTA {pct('MOTA'):.1f}  IDF1 {pct('IDF1'):.1f}  IDSW {g.get('IDSW')}  "
          f"FP {g.get('CLR_FP')}  FN {g.get('CLR_FN')}")
    if a.per_seq:
        for s, m in out["per_seq"].items():
            print(f"  {s:22s} HOTA {100 * m.get('HOTA', 0):5.1f}  MOTA {100 * m.get('MOTA', 0):6.1f}  "
                  f"IDF1 {100 * m.get('IDF1', 0):5.1f}  IDSW {m.get('IDSW')}")


if __name__ == "__main__":
    main()

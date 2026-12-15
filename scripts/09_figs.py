"""Figuras de resultado para a apresentação, lidas de metrics/summary.csv e metrics/map_val.csv.

  reports/figs/zs_vs_ft_teste.png   HOTA por rastreador (sem treino x ajustado) + decomposição do BoT-SORT
  reports/figs/curva_treino.png     quanto treino x resultado (mAP na validação e HOTA no teste)

Uso: python 09_figs.py
"""
from __future__ import annotations

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

import smd  # noqa: E402

FIGS = smd.ROOT / "reports" / "figs"
C_ZS, C_FT = "#257de0", "#f47230"          # categórico: slot 1 (azul), slot 2 (laranja)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
TRK = [("sort", "SORT"), ("bytetrack", "ByteTrack"), ("botsort", "BoT-SORT"), ("botsort_cmc", "BoT-SORT\n+ CMC")]
# ép. 1 do treino curto: valor do avaliador do rfdetr no log (checkpoint não guardado)
EP1 = {"name": "ft_s20_ep1 (log)", "imgs_seen": 652, "mAP50": 0.936, "mAP50_95": 0.609}

plt.rcParams.update({"font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "font.family": "DejaVu Sans"})


def summary():
    rows = [r for r in csv.DictReader(open(smd.METRICS / "summary.csv")) if float(r["iou"]) == 0.5]
    return {(r["run"], r["split"]): {k: float(v) for k, v in r.items() if k not in ("run", "split")} for r in rows}


COMMA = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))
# etapas do treino em posições igualmente espaçadas (o rótulo traz a contagem de imagens)
STAGE = {0: (0, "sem treino\n0 imagens"), 160: (1, "80 img × 2 ép.\n160 imagens"), 652: (2, "época 1\n652 imagens"),
         1304: (3, "época 2\n1.304 imagens"), 1956: (4, "época 3\n1.956 imagens")}


def style(ax, ymax=100):
    ax.set_ylim(0, ymax)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def bars(ax, labels, zs, ft):
    x = range(len(labels))
    w = 0.38
    for off, vals, col in ((-w / 2, zs, C_ZS), (w / 2, ft, C_FT)):
        b = ax.bar([i + off for i in x], vals, w, color=col, edgecolor="white", lw=2)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 1.2, f"{v:.1f}".replace(".", ","), ha="center",
                    va="bottom", fontsize=10, color=INK)
    ax.set_xticks(list(x), labels)


def fig_zs_vs_ft(S):
    cfg = "calibrada"
    zs = [100 * S[(f"rfdetr_m_zs__{t}__{cfg}", "test")]["HOTA"] for t, _ in TRK]
    ft = [100 * S[(f"rfdetr_m_ft__{t}__{cfg}", "test")]["HOTA"] for t, _ in TRK]
    mets = [("DetA", "DetA\n(detecção)"), ("AssA", "AssA\n(associação)"), ("IDF1", "IDF1\n(identidade)"),
            ("MOTA", "MOTA")]
    bz = S[(f"rfdetr_m_zs__botsort__{cfg}", "test")]
    bf = S[(f"rfdetr_m_ft__botsort__{cfg}", "test")]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1]})
    bars(a1, [n for _, n in TRK], zs, ft)
    a1.set_title("HOTA no teste por rastreador", loc="left", color=INK, fontsize=13)
    bars(a2, [n for _, n in mets], [100 * bz[m] for m, _ in mets], [100 * bf[m] for m, _ in mets])
    a2.set_title("De onde veio o ganho (BoT-SORT, teste)", loc="left", color=INK, fontsize=13)
    for a in (a1, a2):
        style(a)
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_ZS), plt.Rectangle((0, 0), 1, 1, color=C_FT)],
               labels=["Sem treino (pesos COCO, classe boat)", "Ajustado ao SMD (3 épocas, 652 imagens)"],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02), labelcolor=INK)
    fig.text(0.01, -0.02, "RF-DETR Medium (DINOv2 ViT-S) · teste-limpo: 8 vídeos, 37.545 caixas · IoU 0,5 · "
             "limiares calibrados na validação", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIGS / "zs_vs_ft_teste.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(out)


def fig_curva(S):
    M = list(csv.DictReader(open(smd.METRICS / "map_val.csv"))) + [EP1]
    M = sorted(({k: (float(v) if k != "name" and k != "weights" else v) for k, v in r.items()} for r in M),
               key=lambda r: r["imgs_seen"])
    xs = [STAGE[int(r["imgs_seen"])][0] for r in M]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    for key, col, lab in (("mAP50", C_ZS, "mAP50"), ("mAP50_95", C_FT, "mAP50-95")):
        ys = [r[key] for r in M]
        a1.plot(xs, ys, color=col, lw=2, zorder=2)
        for r, y in zip(M, ys):
            log = "log" in r["name"]
            a1.plot(STAGE[int(r["imgs_seen"])][0], y, "o", ms=8, mfc="white" if log else col, mec=col, mew=2, zorder=3)
        a1.text(xs[-1] + 0.12, ys[-1], lab, color=INK, va="center", fontsize=11)
        for r, y in zip(M, ys):
            a1.text(STAGE[int(r["imgs_seen"])][0], y + 0.018, f"{y:.3f}".replace(".", ","), ha="center", fontsize=9, color=INK2)
    a1.set_ylim(0.5, 1.0)
    a1.set_xlim(-0.4, 4.9)
    a1.set_xticks(xs, [STAGE[int(r["imgs_seen"])][1] for r in M], fontsize=9)
    a1.yaxis.set_major_formatter(COMMA)
    a1.set_title("mAP na validação (171 imagens)", loc="left", color=INK, fontsize=13)
    a1.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, mew=2, ms=8)],
              labels=["valor registrado no treino (checkpoint não guardado)"], loc="lower right",
              frameon=False, fontsize=9, labelcolor=INK2)

    pts = [(0, "rfdetr_m_zs"), (160, "rfdetr_m_bench"), (1304, "rfdetr_m_ft")]
    pts = [(STAGE[x][0], 100 * S[(f"{d}__bytetrack__calibrada", "test")]["HOTA"], STAGE[x][1]) for x, d in pts
           if (f"{d}__bytetrack__calibrada", "test") in S]
    a2.plot([p[0] for p in pts], [p[1] for p in pts], color=C_ZS, lw=2, marker="o", ms=8, zorder=3)
    for x, y, _ in pts:
        a2.text(x, y + 0.8, f"{y:.1f}".replace(".", ","), ha="center", fontsize=10, color=INK)
    a2.set_ylim(45, 70)
    a2.set_xlim(-0.4, 4.9)
    a2.set_xticks([p[0] for p in pts], [p[2] for p in pts], fontsize=9)
    a2.set_title("HOTA no teste (ByteTrack, calibrado)", loc="left", color=INK, fontsize=13)
    for a in (a1, a2):
        a.yaxis.grid(True, color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.tick_params(length=0)
    fig.text(0.01, -0.04, "Mesmo avaliador (pycocotools) em todos os pontos de mAP · treino de "
             "1 época = 652 imagens · eixos y não começam em zero", color=INK2, fontsize=9)
    fig.tight_layout()
    out = FIGS / "curva_treino.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    FIGS.mkdir(parents=True, exist_ok=True)
    S = summary()
    fig_zs_vs_ft(S)
    fig_curva(S)

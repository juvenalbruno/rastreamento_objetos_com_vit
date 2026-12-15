"""Caminhos, divisão treino/val/teste e utilitários comuns do projeto (SMD, Grupo 4)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMD = DATA / "SMD"
MOT = DATA / "mot"            # data/mot/SMD/<seq>/gt/gt.txt + seqinfo.ini
SEQMAPS = MOT / "seqmaps"     # data/mot/seqmaps/<split>.txt
DETS = ROOT / "dets"          # dets/<detector>/<seq>.txt (formato MOT det)
RESULTS = ROOT / "results"    # results/<det>__<trk>__<cfg>/<seq>.txt
METRICS = ROOT / "metrics"
REPORTS = ROOT / "reports"

# Caches de modelos no SSD (o disco interno do Mac está cheio).
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))

W, H, FPS = 1920, 1080, 30

# Divisão por vídeo de Moosbauer et al. (2019), só VIS.
# MVI_0799_VIS_OB fica fora do treino de propósito: é o terceiro vídeo do estudo On-board (CMC).
VAL = ["MVI_1469_VIS", "MVI_1578_VIS", "MVI_0790_VIS_OB"]
TEST_CLEAN = [
    "MVI_1448_VIS_Haze", "MVI_1474_VIS", "MVI_1486_VIS", "MVI_1582_VIS",
    "MVI_1612_VIS", "MVI_1626_VIS", "MVI_1627_VIS", "MVI_1640_VIS",
]
TEST_FULL = TEST_CLEAN + ["MVI_1484_VIS", "MVI_0797_VIS_OB"]  # 0797 e 1484 têm muitas caixas sem trilha
ONBOARD = ["MVI_0790_VIS_OB", "MVI_0797_VIS_OB", "MVI_0799_VIS_OB"]
HELD_OUT = set(VAL) | set(TEST_FULL) | set(ONBOARD)

# Classes do SMD: 1 Ferry, 2 Buoy, 3 Vessel/ship, 4 Speed boat, 5 Boat, 6 Kayak, 7 Sail boat,
# 8 Swimming person, 9 Flying bird/plane, 10 Other.
SMD_CLASSES = {1: "Ferry", 2: "Buoy", 3: "Vessel/ship", 4: "Speed boat", 5: "Boat",
               6: "Kayak", 7: "Sail boat", 8: "Swimming person", 9: "Flying bird/plane", 10: "Other"}
DISTRACTOR_SMD = {8, 9}       # no gt.txt viram classe 8 (distractor do MOT17)


def _visible(paths):
    return sorted(p for p in paths if not p.name.startswith("._"))  # ignora metadados do macOS no exFAT


def all_videos() -> dict[str, Path]:
    """{seq: caminho do .avi} para todos os vídeos VIS."""
    return {p.stem: p for p in _visible(SMD.glob("VIS_*/VIS_*/Videos/*.avi"))}


def all_trackgt() -> dict[str, Path]:
    """{seq: caminho do *_TrackGT.mat} para todos os vídeos VIS com GT."""
    return {p.name.replace("_TrackGT.mat", ""): p for p in _visible(SMD.glob("VIS_*/VIS_*/TrackGT/*_TrackGT.mat"))}


def train_seqs() -> list[str]:
    return sorted(s for s in all_trackgt() if s not in HELD_OUT)


SPLITS = {
    "val": VAL,
    "test": TEST_CLEAN,
    "testfull": TEST_FULL,
    "onboard": ONBOARD,
}


def seq_length(seq: str) -> int:
    """Lê seqLength do seqinfo.ini gerado pelo conversor."""
    for line in (MOT / "SMD" / seq / "seqinfo.ini").read_text().splitlines():
        if line.startswith("seqLength="):
            return int(line.split("=")[1])
    raise ValueError(seq)

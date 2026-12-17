"""Vídeo de demonstração: o detector ViT (RF-DETR) e o rastreador aplicados a um vídeo do SMD.

Dois modos:
  --live   roda o detector ViT quadro a quadro e o rastreador na hora (~5 quadros/s no M1);
  padrão   desenha uma rodada já salva em results/<run>/<seq>.txt (alguns segundos).

O vídeo mostra as caixas, o ID de cada navio, o rastro dos últimos 1,5 s e um painel com o modelo,
o quadro e, no modo ao vivo, o tempo do detector. No modo ao vivo, o rastreador usa a configuração
calibrada do detector ajustado (τ 0,6, buffer 30), que é a mesma dos artigos.

Uso:
  python 11_video_demo.py --live --seq MVI_1582_VIS                          # ViT + BoT-SORT ao vivo
  python 11_video_demo.py --live --seq MVI_0799_VIS_OB --tracker botsort_cmc   # câmera a bordo, com CMC
  python 11_video_demo.py --run rfdetr_m_ft__botsort__calibrada --seq MVI_1582_VIS
Saída: reports/videos/<seq>__<modo>.mp4 (1280×720, H.264, 30 quadros/s)
"""
from __future__ import annotations

import argparse
import collections
import colorsys
import importlib
import os
import shutil
import subprocess
import time
import warnings

warnings.filterwarnings("ignore")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import smd  # noqa: E402

OUT_W, OUT_H = 1280, 720
TRAIL = 45  # quadros de rastro (1,5 s a 30 quadros/s)
WEIGHTS = smd.ROOT / "runs" / "rfdetr_m_ft_s20" / "checkpoint_best_total.pth"
TRACKER_NAME = {"sort": "SORT", "bytetrack": "ByteTrack", "botsort": "BoT-SORT", "botsort_cmc": "BoT-SORT + CMC"}


def color(tid: int):
    h = (tid * 0.61803) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


def load_font(size: int):
    for p in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default()


class Painter:
    def __init__(self, src_w: int, src_h: int, header: list[str]):
        self.s = OUT_W / src_w
        self.header = header
        self.trails: dict[int, collections.deque] = {}
        self.font = load_font(20)
        self.font_b = load_font(22)

    def draw(self, bgr, tracks, info: str):
        img = cv2.resize(bgr, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        seen = set()
        for tid, x1, y1, x2, y2 in tracks:
            seen.add(tid)
            x1, y1, x2, y2 = (int(round(v * self.s)) for v in (x1, y1, x2, y2))
            self.trails.setdefault(tid, collections.deque(maxlen=TRAIL)).append(((x1 + x2) // 2, y2))
        for tid in list(self.trails):
            if tid not in seen:  # trilha perdida: o rastro some aos poucos
                self.trails[tid].popleft()
                if not self.trails[tid]:
                    del self.trails[tid]
        for tid, pts in self.trails.items():
            if len(pts) > 1:
                cv2.polylines(img, [np.array(pts, np.int32)], False, color(tid), 2, cv2.LINE_AA)
        boxes = [(tid, *(int(round(v * self.s)) for v in xyxy)) for tid, *xyxy in tracks]
        for tid, x1, y1, x2, y2 in boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), color(tid), 2)
        for tid, x1, y1, x2, y2 in boxes:  # rótulos depois das caixas, para nenhuma caixa cobrir um ID
            c = color(tid)
            label = str(tid)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            ty = max(y1 - 4, th + 6)
            cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), c, -1)
            cv2.putText(img, label, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
        # painel no canto superior esquerdo (PIL para escrever com acentos)
        lines = self.header + [info]
        x0, y0, pad, lh = 16, 16, 12, 28
        w = int(max(self.font_b.getlength(lines[0]), *(self.font.getlength(t) for t in lines[1:]))) + 2 * pad
        h = lh * len(lines) + 2 * pad - 6
        roi = img[y0:y0 + h, x0:x0 + w]
        img[y0:y0 + h, x0:x0 + w] = (roi * 0.3 + np.array([58, 36, 16]) * 0.7).astype(np.uint8)  # tinta #10243A
        pil = Image.fromarray(img[:, :, ::-1])
        d = ImageDraw.Draw(pil)
        for k, t in enumerate(lines):
            d.text((x0 + pad, y0 + pad + k * lh), t, font=self.font_b if k == 0 else self.font,
                   fill=(246, 244, 239) if k == 0 else (191, 208, 222))
        return np.asarray(pil)[:, :, ::-1].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", default="MVI_1582_VIS")
    ap.add_argument("--live", action="store_true", help="roda o detector ViT e o rastreador agora")
    ap.add_argument("--tracker", default="botsort", choices=list(TRACKER_NAME), help="modo ao vivo")
    ap.add_argument("--weights", default=str(WEIGHTS), help="modo ao vivo: checkpoint do RF-DETR ajustado")
    ap.add_argument("--run", default="rfdetr_m_ft__botsort__calibrada", help="modo cache: rodada em results/")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    n = smd.seq_length(a.seq)
    if a.max_frames:
        n = min(n, a.max_frames)
    cap = cv2.VideoCapture(str(smd.all_videos()[a.seq]))
    src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if a.live:
        import supervision as sv
        import torch
        import rfdetr
        track = importlib.import_module("04_track")
        model = rfdetr.RFDETRMedium(pretrain_weights=a.weights)
        trk_cls, kw, min_score = track.build(a.tracker, {})
        tracker = trk_cls(frame_rate=smd.FPS, **kw)
        need_frames = bool(kw.get("enable_cmc"))
        sync = torch.mps.synchronize if torch.backends.mps.is_available() else (lambda: None)
        mode = f"vivo_{a.tracker}"
        header = ["Detector ViT: RF-DETR Medium (DINOv2 ViT-S), ajustado ao SMD",
                  f"Rastreador: {TRACKER_NAME[a.tracker]} · rodando ao vivo no M1"]
    else:
        R = np.loadtxt(smd.ROOT / "results" / a.run / f"{a.seq}.txt", delimiter=",", ndmin=2)
        det, trk = a.run.split("__")[:2]
        mode = a.run
        header = [f"Detector ViT: RF-DETR Medium (DINOv2 ViT-S), {'ajustado ao SMD' if det.endswith('_ft') else 'sem treino'}",
                  f"Rastreador: {TRACKER_NAME.get(trk, trk)} · rodada salva em results/"]

    out = a.out or str(smd.ROOT / "reports" / "videos" / f"{a.seq}__{mode}.mp4")
    smd.ROOT.joinpath("reports", "videos").mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"avc1"), smd.FPS, (OUT_W, OUT_H))
    assert writer.isOpened(), "o OpenCV não abriu o gravador H.264 (avc1)"
    painter = Painter(src_w, src_h, header)
    ids, times = set(), []
    t_start = time.perf_counter()
    for f in range(1, n + 1):
        ok, bgr = cap.read()
        if not ok:
            print(f"aviso: o vídeo terminou no quadro {f - 1}")
            break
        if a.live:
            rgb = np.ascontiguousarray(bgr[:, :, ::-1])
            sync()
            t0 = time.perf_counter()
            d = model.predict(rgb, threshold=min_score, include_source_image=False)
            sync()
            ms = 1000 * (time.perf_counter() - t0)
            times.append(ms)
            dets = sv.Detections(xyxy=np.asarray(d.xyxy, np.float32), confidence=np.asarray(d.confidence, np.float32),
                                 class_id=np.zeros(len(d), int))
            o = tracker.update(dets, frame=bgr) if need_frames else tracker.update(dets)
            tracks = [] if o.tracker_id is None else [
                (int(t) + 1, *map(float, xy)) for xy, t in zip(o.xyxy, o.tracker_id) if t >= 0]
            info = f"{a.seq} · quadro {f}/{n} · {len(tracks)} navios · detector {ms:.0f} ms/quadro"
        else:
            rows = R[R[:, 0] == f]
            tracks = [(int(t), x, y, x + w, y + h) for _, t, x, y, w, h, *_ in rows]
            info = f"{a.seq} · quadro {f}/{n} · {len(tracks)} navios rastreados"
        ids.update(t[0] for t in tracks)
        writer.write(painter.draw(bgr, tracks, info))
        if f % 100 == 0:
            print(f"  quadro {f}/{n} ({time.perf_counter() - t_start:.0f} s)", flush=True)
    cap.release()
    writer.release()
    if shutil.which("ffmpeg"):  # recomprime: o H.264 do OpenCV sai ~4× maior que o necessário
        tmp = out + ".tmp.mp4"
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-c:v", "libx264", "-crf", "23",
                            "-preset", "slow", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp])
        if r.returncode == 0:
            os.replace(tmp, out)
    msg = f"{out}: {f} quadros, {len(ids)} IDs, {time.perf_counter() - t_start:.0f} s no total"
    if times:
        msg += f", detector {np.mean(times[10:] or times):.0f} ms/quadro"
    print(msg)


if __name__ == "__main__":
    main()

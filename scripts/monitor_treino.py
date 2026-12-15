"""Painel de acompanhamento do fine-tuning do RF-DETR (atualiza sozinho; Ctrl+C para sair).

Uso (no Terminal):
  ~/.venvs/vit-smd/bin/python /Volumes/juvenal_ssd/ViT/scripts/monitor_treino.py
  ~/.venvs/vit-smd/bin/python /Volumes/juvenal_ssd/ViT/scripts/monitor_treino.py --once      # mostra uma vez e sai

Lê os registros do TensorBoard do treino (a cada 50 passos e ao fim de cada época), não interfere no treino.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import subprocess
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HOME = Path.home()
DEF_RUN = HOME / "vit_train" / "runs" / "rfdetr_m_ft_s20"
DEF_LOG = HOME / "vit_train" / "train_rfdetr_m_ft_s20.log"


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def hm(t: float) -> str:
    return time.strftime("%H:%M", time.localtime(t))


def dur(s: float) -> str:
    s = int(max(s, 0))
    return f"{s // 3600}h{(s % 3600) // 60:02d}min" if s >= 3600 else f"{s // 60}min"


def read_events(run: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    fs = sorted(glob.glob(str(run / "events.out.tfevents.*")))
    if not fs:
        return {}
    ea = EventAccumulator(fs[-1], size_guidance={"scalars": 0})
    ea.Reload()
    return {t: ea.Scalars(t) for t in ea.Tags()["scalars"]}


def panel(run: Path, log: Path) -> str:
    out = []
    now = time.time()
    alive = bool(sh("pgrep -f 'python.*07_train.py'"))
    cfg = {}
    if (run / "training_config.json").exists():
        cfg = json.loads((run / "training_config.json").read_text())
        cfg = cfg.get("train_config", cfg)
    epochs = int(cfg.get("epochs", 0) or 0)
    bs, acc = int(cfg.get("batch_size", 1) or 1), int(cfg.get("grad_accum_steps", 1) or 1)
    n_img = 0
    ds = cfg.get("dataset_dir")
    if ds and Path(ds, "train", "_annotations.coco.json").exists():
        n_img = len(json.loads(Path(ds, "train", "_annotations.coco.json").read_text())["images"])
    spe = math.ceil(math.ceil(n_img / bs) / acc) if n_img else 0  # passos de otimização por época (estimado)

    ev = read_events(run)
    steps = ev.get("train/lr") or ev.get("train/loss") or []
    ep_ev = ev.get("epoch", [])
    # passos por época medidos, se já houve virada de época
    turn = next((e.step for e in ep_ev if e.value >= 1), None)
    if turn:
        spe = turn
    total = spe * epochs if spe and epochs else 0

    status = "RODANDO" if alive else ("TERMINOU" if (run / "checkpoint_best_total.pth").exists() else "PARADO")
    out.append(f"Treino RF-DETR  [{run.name}]   {time.strftime('%H:%M:%S')}   estado: {status}")
    out.append("-" * 78)
    out.append(f"Dados: {n_img} imagens de treino | lote {bs} x acúmulo {acc} | {epochs} épocas | "
               f"~{spe} passos/época")
    if steps:
        last = steps[-1]
        ep_now = int(ep_ev[-1].value) + 1 if ep_ev else 1
        pct = 100 * last.step / total if total else 0
        out.append(f"Progresso: passo {last.step} de ~{total} ({pct:.0f}%)  |  época {ep_now} de {epochs}  |  "
                   f"último registro às {time.strftime('%H:%M:%S', time.localtime(last.wall_time))}")
        if len(steps) >= 2:
            a, b = steps[-2], steps[-1]
            sp_last = (b.wall_time - a.wall_time) / max(b.step - a.step, 1)
            sp_avg = (b.wall_time - steps[0].wall_time) / max(b.step - steps[0].step, 1)
            sp = sp_last
            n_val_left = max(epochs - len(ev.get("val/ema_mAP_50", [])), 0)
            rest = (total - b.step) * sp + n_val_left * 90
            out.append(f"Velocidade: {sp_last:.1f} s/passo (últimos 50)  |  média {sp_avg:.1f} s/passo")
            nxt = spe * ep_now
            if nxt > b.step:
                out.append(f"Previsão: fim da época {ep_now} ~{hm(b.wall_time + (nxt - b.step) * sp + 90)}  |  "
                           f"fim do treino ~{hm(b.wall_time + rest)} (faltam ~{dur(b.wall_time + rest - now)})")
        else:
            out.append("Velocidade: aguardando o 2º registro (a cada 50 passos)")
    else:
        out.append("Progresso: carregando o modelo / aguardando o 1º registro (passo 50)")

    out.append("")
    out.append("mAP na validação (171 imagens, pesos EMA) por época:")
    m50, m5095 = ev.get("val/ema_mAP_50", []), ev.get("val/ema_mAP_50_95", [])
    if m50:
        for i, (a, b) in enumerate(zip(m50, m5095 or m50), 1):
            out.append(f"  época {i}: mAP50 = {a.value:.3f}   mAP50-95 = {b.value:.3f}   "
                       f"({time.strftime('%H:%M', time.localtime(a.wall_time))})")
    else:
        out.append("  (ainda nenhuma época concluída)")
    best = run / "checkpoint_best_total.pth"
    if best.exists():
        out.append(f"  melhor modelo salvo: {best}  ({time.strftime('%H:%M', time.localtime(best.stat().st_mtime))})")

    out.append("")
    swap = sh("sysctl -n vm.swapusage")
    m = re.search(r"total = ([\d,.]+)M\s+used = ([\d,.]+)M", swap)
    swap_txt = (f"swap {float(m.group(2).replace(',', '.')) / 1024:.1f} de {float(m.group(1).replace(',', '.')) / 1024:.1f} GB"
                if m else swap)
    free = sh("memory_pressure | tail -1").replace("System-wide memory free percentage:", "").strip()
    out.append(f"Memória: livre {free}  |  {swap_txt}   (abaixo de ~10% livre o treino fica lento)")
    out.append("Processos que mais usam CPU:")
    for line in sh("ps -Ao pcpu,rss,comm -r | head -6").splitlines()[1:]:
        p = line.split(None, 2)
        if len(p) == 3:
            out.append(f"  {p[0]:>5}% CPU  {int(p[1]) / 1048576:4.1f} GB  {Path(p[2]).name[:50]}")

    errs = []
    if log.exists():
        tail = log.read_text(errors="ignore")[-20000:].replace("\r", "\n").splitlines()
        errs = [ln for ln in tail if re.search(r"Traceback|Error|Killed|out of memory", ln)]
    out.append("")
    out.append("Erros no log: " + ("nenhum" if not errs else "\n  " + "\n  ".join(errs[-3:])))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, default=DEF_RUN)
    ap.add_argument("--log", type=Path, default=DEF_LOG)
    ap.add_argument("--interval", type=int, default=30, help="segundos entre atualizações")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    if a.once:
        print(panel(a.run, a.log))
        return
    try:
        while True:
            txt = panel(a.run, a.log)
            print("\033[2J\033[H" + txt + f"\n\n(atualiza a cada {a.interval}s — Ctrl+C para sair)", flush=True)
            time.sleep(a.interval)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

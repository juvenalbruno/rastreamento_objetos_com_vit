"""Fine-tuning do RF-DETR (backbone DINOv2 ViT) no SMD, classe única "vessel" (etapa 7).

Uso:
  python 07_train.py --epochs 1 --out runs/smoke          # teste curto: mede tempo por época e memória
  python 07_train.py --epochs 10 --batch 1 --accum 4 --out runs/rfdetr_m_ft    # rodada principal no M1

No M1 de 8 GB: lote 1, sem workers e sem multiescala (padrões deste script) para caber na RAM; ~2 s por imagem.

Entrada: data/smd_coco/{train,valid,test} (02_build_coco.py)
Saída:   <out>/checkpoint_best_total.pth (+ logs); usar em 03_detect.py --weights
No M1 o rfdetr treina no MPS com fp16 misto; a atenção deformável usa amostragem por gather (há backward no MPS).
"""
from __future__ import annotations

import argparse
import time
import warnings

warnings.filterwarnings("ignore")

import smd  # noqa: E402

MODELS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="medium", choices=MODELS)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8, help="lote efetivo = batch x accum")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--resolution", type=int, default=None, help="padrão do modelo (M: 576)")
    ap.add_argument("--workers", type=int, default=0, help="0 = carrega no processo principal (economiza RAM)")
    ap.add_argument("--multi-scale", default="off", choices=["off", "per-batch", "per-sample"],
                    help="treino multiescala; 'off' economiza memória no M1")
    ap.add_argument("--dataset", default=str(smd.DATA / "smd_coco"))
    ap.add_argument("--out", default="runs/rfdetr_m_ft", help="relativo ao projeto, ou caminho absoluto")
    ap.add_argument("--ckpt-interval", type=int, default=1, help="épocas entre checkpoints completos (.ckpt, ~535 MB)")
    ap.add_argument("--scheduler", default="cosine", choices=["step", "cosine"])
    a = ap.parse_args()

    import rfdetr
    kw = {"resolution": a.resolution} if a.resolution else {}
    model = getattr(rfdetr, MODELS[a.model])(**kw)
    out = smd.ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model.train(dataset_dir=a.dataset, epochs=a.epochs, batch_size=a.batch,
                grad_accum_steps=a.accum, lr=a.lr, output_dir=str(out), num_workers=a.workers,
                multi_scale=a.multi_scale, expanded_scales=a.multi_scale != "off", lr_scheduler=a.scheduler,
                checkpoint_interval=a.ckpt_interval, early_stopping=True, early_stopping_patience=4)
    print(f"treino concluído em {(time.time() - t0) / 60:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()

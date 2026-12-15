#!/usr/bin/env bash
# Pós-treino: escada de rastreadores + calibração + teste com o detector ajustado, e curva "quanto treino x resultado".
# Rodar de dentro de scripts/, depois que dets/rfdetr_m_ft/ estiver completo:
#   caffeinate -is bash run_ft_pipeline.sh > ../logs/ft_pipeline.log 2>&1
set -euo pipefail
PY=~/.venvs/vit-smd/bin/python
FT=~/vit_train/runs/rfdetr_m_ft_s20
BENCH=../runs/bench_m/checkpoint_best_total.pth
SPLITS="test onboard testfull"

# lê τ e buffer calibrados: calib <det> <rastreador> -> "high=τ buffer=B [min_score=m]"
calib() {
  $PY - "$1" "$2" <<'EOF'
import json, sys
det, trk = sys.argv[1], sys.argv[2]
c = json.load(open(f"../configs/calibrada__{det}.json"))[trk]
s = f"high={c['tau']} buffer={c['buffer']}"
if trk != "sort":
    s += f" min_score={min(0.1, c['tau'])}"
print(s)
EOF
}

echo "== $(date +%T) 1) config artigo, detector ajustado"
$PY 04_track.py --det rfdetr_m_ft --split val $SPLITS --trackers sort bytetrack botsort botsort_cmc

echo "== $(date +%T) 2) calibração na validação"
$PY 06_calibrate.py --det rfdetr_m_ft --trackers sort bytetrack botsort

echo "== $(date +%T) 3) config calibrada no teste (CMC herda a do BoT-SORT)"
for det in rfdetr_m_ft rfdetr_m_zs; do
  cls=""; [ "$det" = rfdetr_m_zs ] && cls="--classes 9"
  for trk in sort bytetrack botsort; do
    $PY 04_track.py --det $det $cls --split $SPLITS --trackers $trk --cfg-name calibrada --set $(calib $det $trk)
  done
  $PY 04_track.py --det $det $cls --split $SPLITS --trackers botsort_cmc --cfg-name calibrada --set $(calib $det botsort)
done

echo "== $(date +%T) 4) mAP na validação COCO (mesmo avaliador para todos)"
$PY 08_map_val.py --name zero_shot --classes 9 --seen 0
$PY 08_map_val.py --name bench_80img --weights $BENCH --seen 160
$PY 08_map_val.py --name ft_s20_ep2 --weights $FT/checkpoint_best_total.pth --seen 1304
$PY 08_map_val.py --name ft_s20_ep3 --weights $FT/last_ema.pth --seen 1956

echo "== $(date +%T) 5) ponto intermediário da curva: checkpoint de 80 imagens no teste"
$PY 03_detect.py --name rfdetr_m_bench --weights $BENCH --splits val test
$PY 06_calibrate.py --det rfdetr_m_bench --trackers bytetrack
$PY 04_track.py --det rfdetr_m_bench --split test --trackers bytetrack --cfg-name calibrada \
    --set $(calib rfdetr_m_bench bytetrack)

echo "== $(date +%T) fim"

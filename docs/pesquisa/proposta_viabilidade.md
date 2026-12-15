# Metodologia do Grupo 4: rastreamento de navios com ViT no Singapore Maritime Dataset

> Prioridade deste plano: chegar a resultados reais até 17/12 com GPU gratuita, usando bibliotecas prontas. No fim de 15/12 já deve existir uma tabela completa de resultados; o resto é melhoria.
> Convenção: **[NÃO VERIFICADO]** marca o que depende de fato ainda não conferido. **[VERIFICADO]** marca o que conferi hoje (14/12) na máquina ou nos arquivos.

---

## 0. Resumo

| Item | Decisão |
|---|---|
| Paradigma | Rastreamento por detecção. O ViT detecta e o rastreador dos artigos associa as detecções entre quadros. |
| Metodologia principal (artigo) | **BoT-SORT** (Aharon; Orfaig; Bobrovsky, 2022). |
| Papel de SORT e ByteTrack | Linhas de base e degraus de uma ablação: SORT → ByteTrack → BoT-SORT sem CMC → BoT-SORT com CMC. |
| Detector ViT | **RF-DETR Medium** (`rfdetr` 1.13.2, Apache-2.0). O backbone é o **DINOv2 ViT**, com patches 16×16 e atenção em janelas, e o modelo dispensa NMS. |
| Plano B / Plano C | B: RT-DETR-L da Ultralytics (híbrido CNN + transformer). C: RF-DETR *zero-shot* filtrando a classe COCO "boat". O plano C é executado de qualquer forma, como linha de base. |
| Biblioteca de rastreamento e avaliação | roboflow **`trackers` 2.7.1**: SORT, ByteTrack e BoT-SORT na mesma API, mais `trackers eval` (HOTA/CLEAR/Identity), que faz parte do material de apoio do professor. |
| Dados | SMD **VIS** (Kaggle mmichelli), divisão por vídeo de Moosbauer et al. (2019). Os IDs vêm do `*_TrackGT.mat`, convertido para o formato MOTChallenge. |
| Ambiente | Kaggle Notebook com "GPU T4 x2" para treino e inferência. MacBook M1 com Python 3.11 para rastreamento, avaliação e figuras. |
| Métrica principal | HOTA. Também MOTA, IDF1, IDSW e o mAP do detector. O FPS é medido separadamente para detector, rastreador e pipeline. |

---

## 1. Decisões

### 1.1 Método de rastreamento

**Principal: BoT-SORT.** Motivos:
1. **Contém os outros dois.** Herda o BYTE do ByteTrack, que herda o Kalman + Hungarian/IoU do SORT. Por isso os três formam uma escada de ablação fácil de explicar, em que cada degrau acrescenta um componente.
2. **É o único dos três com compensação de movimento de câmera (CMC/GMC).** Ele estima uma transformação afim por fluxo óptico esparso com RANSAC e a aplica à média e à covariância do Kalman. Isso importa no VIS On-board, filmado de uma embarcação em movimento.
3. **Usa um Kalman com estado (x, y, w, h).** Esse estado se ajusta melhor a cascos longos, cuja razão de aspecto muda quando o navio gira.
4. **Oferece um segundo ponto de entrada natural para um ViT.** A fusão de custo do BoT-SORT é `min(d_IoU, d_emb)` e pode receber embeddings de aparência gerados por um ViT (ReID opcional).

**Papel dos outros dois:**
- **SORT (Bewley et al., 2016):** linha de base mínima. Usa Kalman de 7 estados e Hungarian sobre IoU, com `max_age=1`, `min_hits=3` e IoU mínimo de 0,3. Mostra o que se perde sem memória de trilhas perdidas e sem as detecções de score baixo.
- **ByteTrack (Zhang et al., 2022):** isola o ganho da associação em dois estágios. As detecções de score baixo recuperam trilhas, mas não criam trilhas novas. Também serve de ponte com o Grupo 3, que usa SORT e ByteTrack com YOLO.

**Custo de rodar os três:** quase nenhum. Todos rodam na CPU, em segundos ou poucos minutos, sobre **as mesmas detecções em cache**.

**Expectativa:** no SMD, o DMSORT (2025, com YOLOv11n e protocolo diferente) encontrou ByteTrack e BoT-SORT praticamente empatados (HOTA 72,15 contra 72,13). Não prometam ganho grande do BoT-SORT. A contribuição do trabalho está na análise por componente.

### 1.2 Detector ViT

- **Principal: RF-DETR Medium (`rfdetr[train]==1.13.2`).**
  - Arquitetura: backbone DINOv2 ViT-S com atenção em janelas (`dinov2_windowed_small`), patches 16×16, projetor multiescala e decoder DETR com atenção deformável (300 queries), treinado com casamento húngaro e sem NMS.
  - COCO AP 54,7 (M).
  - Por que ele: é um **ViT de fato** no backbone. Isso sustenta a narrativa "CNN (YOLO, Grupo 3) vs ViT (Grupo 4)" e se liga a Dosovitskiy et al. (2020) e à tabela YOLO × ViT/DETR dos slides.
  - O fine-tuning cabe em poucas linhas a partir de um COCO JSON e a saída já vem em `supervision.Detections`.
- **Dois usos do mesmo modelo:**
  - (a) **zero-shot**, com pesos COCO, mantendo só a classe "boat". É a linha de base e garante resultado no dia 1.
  - (b) **ajustado ao SMD** com uma classe única, "embarcação".
- **Plano B: RT-DETR-L da Ultralytics.**
  - Treino: `RTDETR('rtdetr-l.pt').train(data='smd.yaml', imgsz=640, epochs=30)`, com rótulos no formato YOLO. Licença AGPL.
  - É o modelo do artigo de Zhao et al. (CVPR 2024), já usado pelo Grupo 2. É **híbrido** (backbone CNN HGNetv2 com encoder/decoder transformer), e isso precisa ser dito explicitamente nos slides.
  - Gerem `det.txt` no mesmo formato e mantenham a mesma pipeline de rastreamento. Não usem `.track()` da Ultralytics, para não trocar o rastreador.
  - Alternativa equivalente: RT-DETRv2 do Hugging Face (`PekingU/rtdetr_v2_r18vd`, exige Python ≥ 3.11).
- **Evitar no prazo:** DETR original e Deformable DETR (convergem devagar), YOLOS, ViTDet (Detectron2) e DEIMv2 (licença não comercial e treino feito pelo repositório).

### 1.3 Onde o ViT entra na pipeline
1. **Obrigatório: detecção.** O RF-DETR, com backbone DINOv2 ViT, gera as caixas e os scores de cada quadro.
2. **Opcional: aparência (ReID) no BoT-SORT.** Um encoder DINOv2 ViT-S/14 (timm `vit_small_patch14_dinov2.lvd142m`, Apache-2.0) implementa `extract_embeddings(detections, frame) → (N, D)` e é passado em `BoTSORTTracker(reid_model=...)`. Os ReIDs prontos (FastReID/OSNet) foram treinados em pessoas e não servem bem para navios.

### 1.4 Subconjunto do SMD e divisão treino/val/teste

**Subconjunto:**
- Só **VIS**.
- O **On-shore** (câmera em plataforma fixa) é a base principal.
- O **On-board** é estudo de caso de câmera em movimento, para o CMC.
- O **NIR** fica fora e entra como trabalho futuro: ele não tem validação no split de Moosbauer, e o prazo é curto.

**Divisão por vídeo de Moosbauer et al. (2019):** os vídeos que mostram os mesmos objetos ficam no mesmo conjunto. **Nunca sorteiem quadros entre treino e teste**, porque quadros vizinhos são quase idênticos e o resultado fica inflado.

Números que **[VERIFICADO]** calculei hoje sobre os 63 TrackGT baixados:

| Conjunto | Vídeos | Quadros com TrackGT | Trilhas (IDs) | Caixas | Uso |
|---|---|---|---|---|---|
| Treino | 25 On-shore (MVI_1451_Haze, 1452_Haze, 1478, 1479, 1481, 1482, 1583, 1584, 1587, 1592, 1609, 1610, 1613, 1614, 1615, 1617, 1619, 1620, 1622, 1623, 1624, 1625, 1644, 1645, 1646) + MVI_0801_OB | 12.409 | 229 | 98.669 | fine-tuning do detector, com 1 de cada 10 quadros (cerca de 1,25 mil imagens) |
| Validação | MVI_1469, MVI_1578, MVI_0790_OB | 1.705 | 20 | 8.997 | early stopping e calibração dos limiares do rastreador |
| **Teste-limpo (principal)** | MVI_1448_Haze, 1474, 1486, 1582, 1612, 1626, 1627, 1640 | 3.912 | 83 | 37.989 | tabela principal |
| Teste completo (secundário) | teste-limpo + MVI_1484 + MVI_0797_OB | 5.112 | 88 | 40.556 | tabela secundária, com ressalva |
| Estudo On-board (CMC) | MVI_0790_OB (3 IDs, 302 caixas), MVI_0797_OB (2 IDs, 767 caixas), MVI_0799_OB (5 IDs, 560 caixas) | 1.800 | 10 | 1.629 | ablação do CMC (amostra pequena, tratar como **estudo de caso**) |

**Por que um teste-limpo:**
- No MVI_0797_OB, 39% das caixas do ObjectGT não têm trilha no TrackGT; no MVI_1484, 25%. Nesses vídeos o detector seria punido com FP que não são erros de verdade.
- O MVI_1640 tem saltos suspeitos de ID. Ele fica no teste-limpo, mas com nota nos slides.
- O MVI_0799_OB não aparece no split de Moosbauer, conforme a lista levantada pela pesquisa. Ele não entra no treino e por isso pode ser usado na avaliação. **[NÃO VERIFICADO]**: não reli a tabela original.

### 1.5 IDs de trilha para a avaliação MOT
O GT **tem IDs**. Cada `*_TrackGT.mat` traz o struct array `Track`, com um elemento por objeto: o índice `o` é o ID e `Track(o).BB` é uma matriz F×4 com `[x, y, w, h]`. As entradas valem `0` antes de o objeto aparecer e `-1` depois que ele some. Isso foi confirmado no PDF oficial e em Moosbauer et al. (2019).

**Conversão para o formato MOTChallenge** (`gt.txt` com 9 colunas: `frame,id,x,y,w,h,conf,classe,vis`):
- `frame = f+1` e `id = o+1`.
- Descartar as linhas com 0 ou −1.
- Recortar as caixas aos limites 1920×1080 e descartar as que ficarem com w ou h ≤ 1.
- `conf = 1`.
- **Não** tirar IDs da ordem das linhas do ObjectGT, porque essa ordem muda entre quadros em cerca de 31% dos casos.
- `seqLength = min(nº de linhas do TrackGT, nº de quadros do vídeo)`, com no máximo 600. Os quadros sem TrackGT não são rastreados nem avaliados.

**Contingência:** se o TrackGT de algum vídeo se mostrar inutilizável, excluam o vídeo. A alternativa seria gerar pseudo-IDs ligando caixas do ObjectGT entre quadros por Hungarian/IoU, já que o IoU médio entre quadros consecutivos é de 0,992. Isso favorece rastreadores baseados em IoU, então só deve ser usado com essa ressalva declarada.

### 1.6 Classes
- **Rastreamento com classe única, "embarcação":** cerca de 7,5% das trilhas trocam de classe ao longo do vídeo, e Moosbauer et al. também tratam o problema como objeto vs. fundo.
- **No `gt.txt`:**
  - classes SMD 1–7 e 10 ("Other") → **classe 1**, que é a classe pontuada;
  - classe 9 (pássaro/avião) → **classe 8 ("distractor" no MOT17)**, decidida pela classe majoritária da trilha. Com o `class_config` padrão `mot17`, detecções sobre esses objetos não contam como FP. No teste há 444 caixas desse tipo.
  - A classe 8 do SMD (pessoa nadando) não tem nenhuma caixa.
- **No treino do detector:** caixas das classes 1–7 e 10 numa categoria única. As classes 8 e 9 e as entradas com `Object==0` são descartadas.

---

## 2. Arquitetura da pipeline

```mermaid
flowchart LR
  A[Vídeo AVI MJPEG<br/>1920x1080, 30 fps] --> B[Decodificação OpenCV<br/>quadro t, sob demanda]
  B --> C[RF-DETR<br/>DINOv2 ViT: patches 16x16 + autoatenção em janelas<br/>projetor multiescala → decoder deformável, 300 queries<br/>sem NMS]
  C --> D[Detecções t: caixas + score ≥ 0,05<br/>cache det.txt no formato MOT]
  D --> E[Rastreador<br/>1. predição do Kalman<br/>2. CMC afim (só BoT-SORT)<br/>3. associação 1: score alto × trilhas (IoU ou IoU+ReID ViT)<br/>4. associação 2: score baixo × trilhas restantes (IoU)<br/>5. ciclo de vida: nova / perdida / removida]
  B -. quadro para CMC/ReID .-> E
  E --> F[Saída: results.txt MOT<br/>frame,id,x,y,w,h,conf,-1,-1,-1<br/>+ vídeo anotado com IDs]
  F --> G[Avaliação trackers eval<br/>HOTA / MOTA / IDF1 vs gt.txt do TrackGT]
```

**Decisão de engenharia que reduz o risco:** o detector roda **uma única vez** por vídeo, na GPU do Kaggle, e grava `dets/<detector>/<seq>.txt` com todas as detecções de score ≥ 0,05 no formato `frame,-1,x,y,w,h,score,-1,-1,-1`. A partir daí, todos os rastreadores, configurações e ablações rodam no M1 sobre o mesmo cache. Isso deixa a comparação justa e as iterações levam minutos.

---

## 3. Etapas de desenvolvimento

O = obrigatório; Op = opcional.

| # | Etapa | Entregável | Critério de pronto |
|---|---|---|---|
| 0 (O, hoje) | Salvar o que já existe | `.mat` e conversor copiados para o projeto | 126 `.mat` em `data/gt_raw/` |
| 1 (O) | Ambiente | `.venv` local com Python 3.11; notebook Kaggle com o dataset anexado e T4 | `import trackers, supervision, cv2` funciona no Mac; no Kaggle, `torch.cuda.is_available()` é True e `import rfdetr` funciona |
| 2 (O) | GT MOT | `scripts/01_trackgt_to_mot.py` → `data/mot/SMD-{val,test,testfull,onboard}/<seq>/gt/gt.txt` + `seqinfo.ini` + `data/mot/seqmaps/*.txt` | (i) GT avaliado contra ele mesmo dá HOTA = MOTA = IDF1 = 100; (ii) sobreposição visual do GT em 3 quadros (início, meio e fim) de cada vídeo de val/teste está alinhada; (iii) as contagens batem com a tabela 1.4 |
| 3 (O) | Inferência zero-shot | `dets/rfdetr_zs/<seq>.txt` (val + teste) | um arquivo por sequência, cobrindo os quadros 1..seqLength; sobreposição visual coerente |
| 4 (O) | Rastreamento | `scripts/04_track.py` → `results/<det>__<trk>__<cfg>/<seq>.txt` | SORT, ByteTrack e BoT-SORT (com e sem CMC) rodam em todas as sequências; nenhum ID repetido no mesmo quadro |
| 5 (O) | Avaliação | `scripts/05_eval.py` → `metrics/*.json` + `metrics/summary.csv` | tabela com HOTA, DetA, AssA, MOTA, IDF1, IDSW, FP, FN, MT e ML, agregada e por vídeo. **Marco M1: o resultado mínimo está garantido.** |
| 6 (O) | Dataset de detecção | `scripts/02_build_coco.py` (Kaggle) → `smd_coco/{train,valid,test}/_annotations.coco.json` + JPGs | cerca de 1,25 mil imagens de treino (1 de cada 10 quadros) e cerca de 170 de validação; 5 imagens conferidas visualmente |
| 7 (O) | Fine-tuning do RF-DETR | notebook `kaggle_train_rfdetr.ipynb` → `checkpoint_best_total.pth` + log | smoke test de 2 épocas sem erro e tempo por época medido; rodada principal concluída, ou early stopping, com mAP50 na validação maior que o do zero-shot |
| 8 (O) | Inferência do modelo ajustado + mAP | `dets/rfdetr_ft/<seq>.txt` + `metrics/det_map.csv` | mAP50, mAP50-95 e APsmall do zero-shot e do ajustado no teste-limpo |
| 9 (O) | Calibração na validação | `configs/trackers.yaml` com a config "calibrada" | limiares escolhidos **só** com a validação e congelados antes de rodar o teste |
| 10 (O) | Experimentos principais e FPS | tabelas R1–R4 (seção 5.6) | todas as células preenchidas |
| 11 (O) | Material qualitativo | `reports/videos/*.mp4` e `reports/figs/*.png` | 2 vídeos com IDs e rastros (um On-shore, um On-board) e 4 figuras |
| 12 (Op) | ReID com ViT (DINOv2) no BoT-SORT | linha extra na tabela R2 | roda no teste-limpo |
| 13 (Op) | Comparação CNN × ViT | YOLO (Ultralytics) treinado no mesmo COCO/YOLO, ou `det.txt` do Grupo 3 | mesma pipeline, mesmo split, mesmo avaliador |
| 14 (Op) | Teste completo e NIR | tabelas extras | só se sobrar tempo |

### Esboços de código (para orientar; nomes de parâmetros a conferir com `help()`)

**Inferência** (`03_detect.py`, no Kaggle):
```python
from rfdetr import RFDETRMedium
import cv2
model = RFDETRMedium()   # zero-shot; ajustado: RFDETRMedium(pretrain_weights=".../checkpoint_best_total.pth")  [NÃO VERIFICADO: forma exata de carregar o checkpoint]
cap = cv2.VideoCapture(video_path); f = 0
with open(out_txt, "w") as fh:
    while f < seq_len:
        ok, bgr = cap.read()
        if not ok: break
        f += 1
        det = model.predict(bgr[:, :, ::-1].copy(), threshold=0.05)   # [NÃO VERIFICADO: o predict espera RGB]
        if zero_shot: det = det[det.class_id == BOAT_ID]               # conferir o id de 'boat' em model.class_names
        for (x1, y1, x2, y2), s in zip(det.xyxy, det.confidence):
            fh.write(f"{f},-1,{x1:.1f},{y1:.1f},{x2-x1:.1f},{y2-y1:.1f},{s:.4f},-1,-1,-1\n")
```

**Rastreamento** (`04_track.py`, no Mac):
```python
import numpy as np, cv2, supervision as sv
from trackers import SORTTracker, ByteTrackTracker, BoTSORTTracker   # [NÃO VERIFICADO: caminho de import]
D = np.loadtxt(det_txt, delimiter=",", ndmin=2)
tracker = BoTSORTTracker(frame_rate=30, high_conf_det_threshold=0.6, track_activation_threshold=0.7,
                         lost_track_buffer=30, enable_cmc=True, cmc_method="sparseOptFlow")
cap = cv2.VideoCapture(video_path)
for f in range(1, seq_len + 1):
    ok, frame = cap.read()
    d = D[D[:, 0] == f]
    dets = sv.Detections(xyxy=np.c_[d[:, 2], d[:, 3], d[:, 2] + d[:, 4], d[:, 3] + d[:, 5]],
                         confidence=d[:, 6], class_id=np.zeros(len(d), int))
    out = tracker.update(dets, frame=frame)
    for (x1, y1, x2, y2), tid, c in zip(out.xyxy, out.tracker_id, out.confidence):
        if tid >= 0: res.write(f"{f},{tid},{x1:.1f},{y1:.1f},{x2-x1:.1f},{y2-y1:.1f},{c:.3f},-1,-1,-1\n")
```
Alinhamento assumido: a linha `f` do TrackGT corresponde ao quadro `f-1` (base 0) do vídeo. **[NÃO VERIFICADO]**: a sobreposição visual da Etapa 2 confirma, principalmente no MVI_0790_OB, em que o ObjectGT tem 1010 quadros e o vídeo 600.

### Cronograma dia a dia (14 a 17/12/2026)

| Quando | O que fazer | Tipo |
|---|---|---|
| **14/12, noite** (30–60 min) | Etapa 0: copiar os `.mat` e o conversor, porque o scratchpad pode ser apagado. `git init`. Conferir se a conta Kaggle tem GPU e Internet habilitadas (o Kaggle costuma exigir verificação por telefone). Mandar mensagem ao Grupo 3 propondo o mesmo split, o mesmo conversor de GT e o mesmo avaliador. | O |
| **15/12, 08h–10h** | Etapa 1 (ambiente local e Kaggle) e Etapa 2 (GT MOT e validações). | O |
| **15/12, 10h–11h** | Etapa 3 no Kaggle: inferência zero-shot em val + teste, cerca de 6,8 mil quadros (estimativa de 10 a 20 min na T4, **[NÃO VERIFICADO]**). Medir o FPS do detector junto. | O |
| **15/12, 11h–13h** | Etapa 6 (COCO de treino) e smoke test da Etapa 7, com 2 épocas. **Portão G2:** com o tempo por época medido, escolher resolução e número de épocas para que o treino termine até 16/12 às 08h. Disparar a rodada principal com "Save Version → Save & Run All", que segue sem o navegador aberto, com limite de 12 h. Se o RF-DETR não treinar até as 18h, disparar o **plano B** (RT-DETR-L) para rodar durante a noite. | O |
| **15/12, 14h–19h** | No Mac: Etapas 4 e 5 com as detecções zero-shot e a config "artigo"; GT-oráculo (E0). **Marco M1:** primeira tabela completa. | O |
| **15/12, noite** | Etapa 9 (calibração na validação com as detecções zero-shot); renderizar 1 vídeo qualitativo; acompanhar o log do treino. | O |
| **16/12, 08h–10h** | **Portão G3:** pegar `checkpoint_best_total.pth`, ou o melhor checkpoint intermediário, e rodar a Etapa 8 (inferência + mAP + FPS). Se o ajustado for pior que o zero-shot na validação, o zero-shot vira o detector principal e o fine-tuning vai para "limitações". | O |
| **16/12, 10h–14h** | Etapa 10: tabela R2 (2 detectores × 4 variantes de rastreador × 2 configs) e ablações E3 (CMC On-board, IoU 0,3, curva de τ). Recalibrar na validação com o detector ajustado, se os scores mudarem. | O |
| **16/12, 14h–18h** | Etapa 12 (ReID DINOv2) **ou** Etapa 13 (YOLO / Grupo 3): escolher só uma. Teste completo, se for barato. | Op |
| **16/12, 18h–22h** | Etapa 11 (figuras e vídeos) e rascunho dos slides. **Congelar os experimentos às 22h.** | O |
| **17/12, manhã** | Nenhum experimento novo. Revisar os números contra `metrics/summary.csv`, ensaiar e ter backup offline (PDF e MP4). | O |

**Portão G1 (15/12, 10h):** se a Etapa 2 não fechar, nada à frente vale. Isso é o mais importante do dia; o protótipo do conversor já existe e foi testado no MVI_1624.

---

## 4. Ambiente e estrutura do repositório

### 4.1 Mac (M1, 8 GB)
- **[VERIFICADO]** Já estão instalados `/opt/homebrew/bin/python3.11`, `python3.13`, `uv`, `ffmpeg` e `ffprobe`. O Python 3.9.6 do sistema não serve, porque `trackers`, `supervision` 0.33 e `rfdetr` exigem Python ≥ 3.10.
- **[VERIFICADO]** O disco tem só **cerca de 10 GiB livres**. Não baixem o dataset inteiro (5,73 GB). No Mac, só os vídeos VIS de val e teste, que somam **cerca de 1,17 GB** segundo a lista de arquivos do Kaggle.
- Os quadros são decodificados sob demanda; nada de extrair todos os JPGs.

```bash
cd ~/Desktop/ViT && git init
mkdir -p data/gt_raw data/videos scripts configs notebooks dets results metrics reports/figs reports/videos
cp /tmp/scratchpad/smdgt/*.mat data/gt_raw/
cp /tmp/scratchpad/scripts/trackgt_to_mot.py scripts/01_trackgt_to_mot.py
uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install "trackers==2.7.1" "supervision==0.33.4" opencv-python scipy pandas matplotlib tqdm
uv pip install "trackeval==1.3.0"     # só para conferência cruzada (fork já corrigido para NumPy 2)
```

O download de um vídeo isolado funciona sem login pela API pública. Um agente anterior já baixou 6 vídeos assim; cada arquivo vem dentro de um `.zip`:
```bash
P="VIS_Onshore/VIS_Onshore/Videos/MVI_1448_VIS_Haze.avi"
curl -L -o data/videos/tmp.zip "https://www.kaggle.com/api/v1/datasets/download/mmichelli/singapore-maritime-dataset/$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1],safe=""))' "$P")"
unzip -o data/videos/tmp.zip -d data/videos && rm data/videos/tmp.zip
```

### 4.2 Kaggle Notebook
- Acelerador **"GPU T4 x2"**, usando uma GPU só (`CUDA_VISIBLE_DEVICES=0`). **Não usem a P100:** o torch 2.15 não publica mais wheels para Pascal.
- Internet ligada. Em "Add Input", anexar `mmichelli/singapore-maritime-dataset`.
- Cota: cerca de 30 h de GPU por semana e sessões de até 12 h. Saída de até 20 GB em `/kaggle/working`.

```python
!python --version
import torch; print(torch.__version__, torch.cuda.is_available())
!pip install -q "rfdetr[train]==1.13.2"
import torch; print(torch.__version__)   # confirmar que o pip não trocou o torch
import glob; print(glob.glob('/kaggle/input/**/MVI_1448*', recursive=True)[:3])  # descobrir o caminho montado
```
- **[NÃO VERIFICADO]** A versão do Python e do torch da imagem atual do Kaggle, se o `pip install rfdetr` preserva o torch e o caminho exato em `/kaggle/input/...`. Por isso os prints acima.
- O Colab com T4 é a reserva se o Kaggle tiver fila.

**Treino principal (sugestão):**
```python
from rfdetr import RFDETRMedium
model = RFDETRMedium(resolution=704)   # múltiplo de 32; cair para 576 (padrão do M) se o smoke test mostrar mais de ~2,5 min por época
model.train(dataset_dir="/kaggle/working/smd_coco", epochs=30, batch_size=4, grad_accum_steps=4,
            lr=1e-4, output_dir="/kaggle/working/rfdetr_m")
```
- **[NÃO VERIFICADO]**:
  - o nome do argumento `resolution`;
  - se o rfdetr exige uma pasta `test/` (criem uma cópia de `valid/`, por segurança);
  - a convenção de `category_id` para classe única;
  - se o redimensionamento é quadrado, o que distorce a imagem 16:9;
  - o tempo real de treino. O cookbook oficial cita 10 a 25 min para 50 épocas com cerca de 1,5 mil imagens a 512 numa T4; a 704 deve levar mais.
- Por que 704: 13,6% das caixas têm menos de 32×32 px na resolução original. Com 1920 → 576, a caixa mediana fica com cerca de 22 px de lado.

### 4.3 Estrutura do repositório
```
ViT/
├── artigos/                      # PDFs (SORT, ByteTrack, BoT-SORT, ViT)
├── configs/
│   ├── split.yaml                # listas de vídeos treino/val/teste-limpo/teste completo/On-board
│   └── trackers.yaml             # configs "artigo" e "calibrada" de cada rastreador
├── data/                         # fora do git
│   ├── gt_raw/                   # *_ObjectGT.mat, *_TrackGT.mat (126 arquivos)
│   ├── videos/                   # só VIS val + teste (~1,17 GB)
│   └── mot/
│       ├── SMD-val/<seq>/gt/gt.txt + seqinfo.ini
│       ├── SMD-test/...  SMD-testfull/...  SMD-onboard/...
│       └── seqmaps/SMD-{val,test,testfull,onboard}.txt   # cabeçalho "name"
├── dets/{rfdetr_zs,rfdetr_ft,gt_oracle}/<seq>.txt        # cache de detecções (formato MOT det)
├── results/<det>__<trk>__<cfg>/<seq>.txt                 # saídas MOT
├── metrics/*.json, summary.csv, det_map.csv, fps.csv
├── notebooks/kaggle_detect.ipynb, kaggle_train_rfdetr.ipynb
├── scripts/
│   ├── 01_trackgt_to_mot.py   02_build_coco.py   03_detect.py
│   ├── 04_track.py            05_eval.py         06_fps_bench.py
│   └── 07_render.py           08_plots.py
└── reports/figs/, reports/videos/
```

---

## 5. Avaliação

### 5.1 Métricas
**Rastreamento**, com `trackers eval` como avaliador principal (paridade declarada com o TrackEval):
- **HOTA**, a métrica principal: `HOTA_α = √(DetA_α·AssA_α)`, com média sobre α = 0,05…0,95. Reportar também DetA, AssA e LocA.
- **MOTA** = 1 − (FN+FP+IDSW)/GT, que pesa mais a detecção.
- **IDF1** = 2·IDTP/(2·IDTP+IDFP+IDFN), que pesa mais a identidade.
- IDSW, FP, FN, MT, ML e Frag.
- Limiar de casamento IoU 0,5 (padrão).
- **Sensibilidade com IoU 0,3** para CLEAR e Identity, porque as caixas do SMD são frouxas e mudam "em degraus" (94% dos pares consecutivos são idênticos). Moosbauer et al. usaram 0,3 pelo mesmo motivo.
- Conferência cruzada de 1 sequência com o `trackeval==1.3.0`, usando `--DO_PREPROC True` e GT nas classes 1 e 8.

Exemplo de chamada **[NÃO VERIFICADO: sintaxe exata; conferir com `trackers eval --help`]**:
```bash
trackers eval --gt_dir data/mot/SMD-test --predictions_dir results/rfdetr_ft__botsort__cal \
  --seqmap data/mot/seqmaps/SMD-test.txt --metrics '[CLEAR,HOTA,Identity]' --threshold 0.5 \
  --output metrics/rfdetr_ft__botsort__cal.json
```

**Detecção** (classe única, teste-limpo, 1 de cada 10 quadros a partir do cache e do `gt.txt`, com pycocotools):
- mAP50, mAP50-95 e APsmall;
- P, R e F1 no limiar usado pelo rastreador;
- F-score máximo com IoU 0,5 e 0,3. Este último é comparável, com ressalvas, ao 0,875 de Moosbauer et al.

### 5.2 Linhas de base
- **Rastreamento:** SORT, a mais simples.
- **Detecção:** RF-DETR zero-shot com a classe COCO "boat".
- **Teto da associação:** GT-oráculo, isto é, as caixas do GT usadas como detecções com score 1. Mostra se o gargalo está na detecção ou na associação.
- (Op) **Detector CNN:** YOLO no mesmo protocolo, ou as detecções do Grupo 3.

### 5.3 Configurações dos rastreadores
Usem sempre `frame_rate=30` e as mesmas detecções. Os padrões do pacote `trackers` diferem dos artigos; o SORT, por exemplo, usa buffer 30 no pacote e `max_age=1` no original. Por isso, configurem tudo explicitamente.

| Rastreador | Config "artigo" | Config "calibrada" (só na validação) |
|---|---|---|
| SORT | detecções pré-filtradas com score ≥ 0,5; `lost_track_buffer=1`, `minimum_consecutive_frames=3`, `minimum_iou_threshold=0.3` (aproxima max_age=1, min_hits=3, **[NÃO VERIFICADO]** equivalência exata) | τ ∈ {0,3; 0,4; 0,5; 0,6} |
| ByteTrack | detecções ≥ 0,1 (piso do original); `high_conf_det_threshold=0.6`, `track_activation_threshold=0.7`, `lost_track_buffer=30`, `minimum_iou_threshold=0.2` | τ_alto ∈ {0,3…0,6}, ativação = τ_alto + 0,1, buffer ∈ {30, 60} |
| BoT-SORT sem CMC | mesmos valores do ByteTrack + `enable_cmc=False` | mesmos valores calibrados |
| BoT-SORT com CMC | + `enable_cmc=True`, `cmc_method="sparseOptFlow"`, `cmc_downscale=2` (precisa de `frame=`) | + testar `ecc` e `orb` (Op) |
| (Op) BoT-SORT + ReID ViT | + `reid_model=DinoV2ReID()` (`appearance_threshold=0.25`, `proximity_threshold=0.5`, EMA 0,9) | — |

Os scores do DETR podem estar em outra escala que os do YOLOX, para o qual 0,6 e 0,7 foram calibrados. Por isso existe a config "calibrada", escolhida na validação e reportada no teste.

### 5.4 Matriz de experimentos

| ID | Pergunta | Configuração | Tipo |
|---|---|---|---|
| E0 | O avaliador e o GT estão certos? Onde fica o teto da associação? | GT contra GT (deve dar 100); GT-oráculo × 3 rastreadores (val + teste) | O |
| E1 | O fine-tuning do ViT melhora a detecção? | zero-shot × ajustado: mAP50, mAP50-95, APsmall, F1 | O |
| E2 (principal) | Quanto vale cada degrau da escada? | {zero-shot, ajustado} × {SORT, ByteTrack, BoT-SORT sem CMC, BoT-SORT com CMC} × {artigo, calibrada}, no teste-limpo | O |
| E3a | Quão sensível o rastreador é ao limiar? | curvas de HOTA, IDF1 e MOTA contra τ_alto (0,1 a 0,7) na validação, ByteTrack e BoT-SORT | O (já é a calibração) |
| E3b | O CMC ajuda com câmera embarcada? | BoT-SORT com e sem CMC no conjunto On-board (0790, 0797, 0799), com detector ajustado e com GT-oráculo | O (estudo de caso, apenas 10 IDs) |
| E3c | Caixas frouxas distorcem a avaliação? | E2 reavaliado com IoU 0,3 | O |
| E4 | O ViT na aparência ajuda? | BoT-SORT + ReID DINOv2 contra sem ReID | Op |
| E5 | CNN vs ViT | YOLO (Grupo 3, ou próprio) contra RF-DETR, mesmo rastreador e mesmo protocolo | Op |
| E6 | Velocidade | protocolo da seção 5.5 | O |

### 5.5 Como medir o FPS (de forma justa e declarada)
1. **Só o detector** (T4 do Kaggle, batch 1, FP32, resolução declarada):
   - 20 iterações de aquecimento;
   - depois 200 quadros, com `torch.cuda.synchronize()` antes de cada leitura do `time.perf_counter()`;
   - sem contar a decodificação do vídeo;
   - reportar média, p50, p95 (ms) e FPS = 1000 / média.
   - Não comparar com os 4,4 ms do artigo do RF-DETR, que foram medidos com TensorRT FP16.
2. **Só o rastreador** (CPU do M1, uma thread):
   - somar o tempo de `update()` sobre o cache de detecções da sequência inteira;
   - FPS = quadros / tempo;
   - no BoT-SORT com CMC, o fluxo óptico entra na conta, mas a decodificação não.
3. **Pipeline completa:** tempo de relógio de um vídeo inteiro (decodificação + detector + rastreador) na T4, declarando o hardware.
4. Não comparar FPS com outros artigos: o hardware é diferente e o FPS do MOTChallenge é autodeclarado.

### 5.6 Tabelas e figuras de resultado
- **R1. Detecção:** Detector | Treino | Resolução | mAP50 | mAP50-95 | APsmall | F1@τ | ms/quadro (T4).
- **R2. Rastreamento (teste-limpo):** Detector | Rastreador | Config | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FP | FN | MT | ML.
- **R3. Ablação do CMC (On-board) e GT-oráculo.**
- **R4. FPS:** detector, rastreador e pipeline.

**Figuras:**
- HOTA por degrau da escada;
- curva de HOTA contra τ;
- HOTA por vídeo (mostra a variância; com cerca de 83 IDs, poucas trocas de ID não são significativas);
- quadros qualitativos com IDs e um exemplo de troca de ID.

**Contexto da literatura**, com aviso de que **não é comparável**: ByteTrack no SMD tem HOTA de cerca de 72 no DMSORT (2025) e cerca de 43 no MAAT (2026), com protocolos e GT diferentes.

---

## 6. Riscos e mitigação

| Risco | Prob. | Mitigação |
|---|---|---|
| **O fine-tuning não termina a tempo** (fila ou cota do Kaggle, erro, lentidão) | Média | O marco M1 (zero-shot) já garante a apresentação. Smoke test antes da rodada longa. Reduzir para 1 de cada 20 quadros, resolução 576 ou 15 épocas. Usar o melhor checkpoint intermediário. Colab como reserva. Plano B (RT-DETR-L) disparado durante a noite se o RF-DETR falhar até 15/12 às 18h. Em último caso, o ajustado vira "limitação / trabalho futuro" e o zero-shot é o detector principal. |
| `pip install` troca o torch no Kaggle e quebra a CUDA | Média | Imprimir a versão antes e depois; fixar a versão do torch; não usar a P100; Colab como alternativa. |
| Python 3.9 local incompatível | — | Já resolvido: Python 3.11 e uv estão instalados **[VERIFICADO]**. |
| Disco do Mac (cerca de 10 GiB livres) e RAM de 8 GB | Alta | Baixar só os vídeos de val e teste (cerca de 1,17 GB); decodificar sob demanda; treino e inferência ficam no Kaggle. |
| Problemas no GT (trilhas faltando em 0797 e 1484; saltos de ID em 1640, 1469 e 1545_NIR) | Certa | Teste-limpo como principal e teste completo como secundário, com resultados por vídeo e nota explícita nos slides. |
| GT desalinhado no tempo (0790_OB, 0799_OB) | Baixa a média | Sobreposição visual na Etapa 2; excluir o vídeo se estiver desalinhado e documentar. |
| Scores do DETR fora da escala dos limiares dos artigos | Alta | Config "calibrada" na validação (E3a). |
| CMC falha no mar (pouca textura, ondas não rígidas) | Média | É justamente uma ablação: reportar de forma honesta. O BoT-SORT sem CMC continua sendo BoT-SORT. |
| On-board pequeno (10 IDs) e resultado ruidoso | Certa | Apresentar como estudo de caso, complementado pelo GT-oráculo e por vídeo qualitativo. |
| Objetos pequenos somem ao reduzir 1920 → 576/704 | Alta | Resolução 704; reportar APsmall. Recorte em blocos (SAHI) fica como trabalho futuro. |
| API do `trackers` diferente do esperado (nomes de parâmetro, `tracker_id = -1`) | Média | Conferir com `help()` na Etapa 1. Reservas: `sort.py` oficial (arquivo único) e o rastreador do Ultralytics com `botsort.yaml`/`bytetrack.yaml` (exige `.track()`, não testado com RT-DETR). |
| Avaliador só pontua "pedestrian" (classe 1) | — | GT com classe 1 (e 8 como distrator); conferência cruzada com trackeval 1.3.0. |
| O professor não aceitar RT-DETR como "ViT" | Baixa | O principal é o RF-DETR, com DINOv2 ViT no backbone. O RT-DETR só entra como plano B, sinalizado como híbrido. |
| Resultados não comparáveis com o Grupo 3 | Média | Oferecer `configs/split.yaml`, o conversor de GT e o comando de avaliação. A comparação é opcional (E5). |
| O scratchpad com os `.mat` ser apagado | Média | Etapa 0 hoje à noite. Em último caso, os 126 `.mat` (cerca de 6,3 MB) podem ser baixados de novo pela API do Kaggle. |

---

## 7. Mapeamento para os 4 blocos da apresentação

**1. Introdução** (3–4 slides)
- Smart ports e por que rastrear navios: segurança, tráfego, contagem.
- O problema de MOT e o paradigma de rastreamento por detecção.
- CNN × ViT: a tabela do professor (contexto local × global, NMS, custo) e o ViT de Dosovitskiy et al. (2020), com patches 16×16 e autoatenção.
- O SMD (Prasad et al., 2017) e seus desafios: alvos pequenos e distantes, névoa e crepúsculo, câmera embarcada, caixas frouxas.
- Perguntas de pesquisa:
  - P1: o ajuste do ViT ao domínio melhora o rastreamento?
  - P2: quanto vale cada componente da escada SORT → ByteTrack → BoT-SORT?
  - P3: o CMC ajuda com câmera embarcada?
  - P4: o gargalo está na detecção ou na associação?

**2. Metodologia** (4–5 slides)
- Diagrama da pipeline (seção 2).
- RF-DETR: DINOv2 ViT, decoder deformável, sem NMS.
- A escada dos três artigos, com as equações-chave:
  - estado do Kalman do SORT e custo IoU com Hungarian;
  - as duas associações do BYTE;
  - Kalman xywh, CMC afim e fusão `min(d_IoU, d_emb)` do BoT-SORT.
- Dados: VIS, split por vídeo de Moosbauer, teste-limpo, IDs vindos do TrackGT, classe única com distrator.
- Métricas (fórmulas de HOTA, MOTA e IDF1) e o protocolo de FPS.

**3. Implementação** (3 slides)
- Ambiente: Kaggle T4 + M1, `rfdetr`, `trackers`, `supervision`, OpenCV.
- Conversões: TrackGT → MOTChallenge, que não tinha conversor público, e ObjectGT → COCO.
- Treino: hiperparâmetros, curva de perda e mAP na validação.
- Cache de detecções e configs "artigo" × "calibrada".
- Problemas encontrados no GT e como foram tratados: um slide que mostra rigor.

**4. Resultados** (4–5 slides)
- R1: detecção zero-shot × ajustada.
- R2: tabela principal e gráfico da escada.
- Ablações: curva de τ, CMC On-board, GT-oráculo, IoU 0,3.
- R4: FPS.
- Vídeo qualitativo com IDs.
- Discussão:
  - limitações (On-board pequeno, GT imperfeito, um único split);
  - contexto da literatura com ressalva;
  - trabalhos futuros: SMD-Plus (caixas melhores, mas sem IDs), NIR, ReID ViT, recorte em blocos, comparação com o Grupo 3.

---

## 8. Suposições não verificadas
1. A imagem do Kaggle tem Python ≥ 3.10, e `pip install rfdetr[train]` preserva um torch com CUDA para T4. O caminho do dataset em `/kaggle/input/...` também não foi conferido.
2. O Kaggle permitir rodar o treino em modo commit ao mesmo tempo que uma sessão interativa com GPU. Se não permitir, façam a inferência zero-shot **antes** de disparar o treino, ou no Colab.
3. O tempo de fine-tuning do RF-DETR-M a 704 com cerca de 1,25 mil imagens numa T4 ficar entre 1 e 2 h (extrapolado do cookbook, que é de confiança média).
4. Detalhes do `rfdetr`:
   - o argumento `resolution`;
   - se a pasta `test/` é obrigatória;
   - o `category_id` para classe única;
   - o redimensionamento quadrado;
   - a convenção RGB no `predict`;
   - como carregar o checkpoint próprio;
   - o id de "boat" em `model.class_names`.
5. Nomes de parâmetros e flags do `trackers` 2.7.1: foram lidos no PyPI e na documentação, mas não executados. Também não foi confirmado se `lost_track_buffer=1` reproduz exatamente o `max_age=1` do SORT.
6. O `trackers eval` tratar a classe 8 do GT como distrator no `class_config` "mot17" com um dataset próprio (a paridade com o TrackEval é declarada pelo fornecedor).
7. A linha `f` do TrackGT corresponder ao quadro `f-1` do vídeo em todos os vídeos de val e teste.
8. 30 fps em todos os vídeos: só 6 foram conferidos com ffprobe. Conferir os demais com `ffprobe` ou `cv2.CAP_PROP_FPS`.
9. O MVI_0799_OB estar fora do split de Moosbauer, segundo a lista reportada pela pesquisa.
10. As câmeras On-shore não terem pan ou zoom. O Kaggle diz apenas "fixed platform".
11. A eficácia do CMC no mar e a capacidade de embeddings DINOv2 genéricos distinguirem navios parecidos: as duas são perguntas experimentais.
12. `timm.create_model("vit_small_patch14_dinov2.lvd142m", img_size=224, num_classes=0)` aceitar 224 no ReID opcional.
13. O professor e o Grupo 3 usarem ou aceitarem o mesmo protocolo de GT e de split.

---

## 9. Conflitos entre as pesquisas e como foram resolvidos
- **Taxa de quadros:** duas pesquisas a deixaram em aberto; a de dataset mediu 30 fps em 6 vídeos. Adotado `frame_rate=30`, com conferência nos demais.
- **"O GT tem IDs?":** sim. O `*_TrackGT.mat` fecha a pergunta em aberto da pesquisa de rastreadores.
- **`seqLength`:** uma pesquisa sugeria o número de quadros do vídeo; outra, o número de linhas do TrackGT. Adotado `min(TrackGT, vídeo)`. Avaliar quadros sem GT transformaria todas as detecções em FP.
- **Classes no GT:** "tudo classe 1" contra "remover as classes 8 e 9". Adotado: classe 1 para embarcações e "Other", e classe 8 (distrator) para pássaro/avião, que é a classe 9 do SMD.
- **Avaliador principal:** uma pesquisa indicava o fork do TrackEval porque ele roda no Python 3.9. Como o Python 3.11 já está instalado, o principal passa a ser o `trackers eval`, que também está no material do professor, e o TrackEval fica como conferência.
- **Estudo On-board:** o "CMC essencial no On-board" precisa ser relativizado. O GT On-board fora do treino tem só 10 IDs, então o resultado é um estudo de caso, não uma conclusão estatística.

**Números que calculei hoje** a partir dos arquivos `/tmp/scratchpad/smdgt/*_TrackGT.mat` (script `/tmp/scratchpad/scripts/split_stats2.py`): as contagens da tabela 1.4; 444 caixas da classe 9 no teste; e os tamanhos dos vídeos de val e teste (cerca de 1,17 GB), tirados da lista de arquivos do Kaggle. O protótipo do conversor TrackGT → MOT está em `/tmp/scratchpad/scripts/trackgt_to_mot.py`. Ele precisa receber o recorte das caixas aos limites da imagem, o mapeamento de classes 1/8 e a geração de `seqinfo.ini`.

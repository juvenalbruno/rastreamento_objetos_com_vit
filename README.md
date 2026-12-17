# Rastreamento de embarcações com ViT no Singapore Maritime Dataset

Trabalho do **Grupo 4** (Juvenal e Tarcisio) na disciplina *Reconhecimento, Classificação e Reconstrução 3D no contexto de Smart Ports* (Prof. Antonio L. Apolinário Júnior, DCC/IC/UFBA).

**Objetivo:** rastrear navios em vídeo com um detector baseado em **Vision Transformer (ViT)**, usando os métodos de rastreamento dos artigos indicados: **SORT**, **ByteTrack** e **BoT-SORT**.

**Abordagem:** *rastreamento por detecção*. O ViT encontra os navios em cada quadro e o rastreador liga essas detecções ao longo do tempo, dando um ID a cada navio.

---

## Sumário

1. [O que é o ViT](#1-o-que-é-o-vit)
2. [Como o projeto está composto](#2-como-o-projeto-está-composto)
3. [Variáveis e parâmetros](#3-variáveis-e-parâmetros)
4. [Como ler os resultados](#4-como-ler-os-resultados)
5. [Referências](#5-referências)

---

## 1. O que é o ViT

O **Vision Transformer** (Dosovitskiy et al., 2020) aplica a imagens o Transformer criado para texto: a imagem vira uma sequência de "palavras" visuais.

```
imagem 224x224
   │  1. corta em patches de 16x16  →  14 x 14 = 196 patches
   ▼
[p1][p2][p3] ... [p196]
   │  2. cada patch (16·16·3 = 768 valores) passa por uma projeção linear  →  1 vetor (token) por patch
   │  3. soma um "embedding de posição" a cada token (o Transformer não sabe onde cada patch fica)
   │     e acrescenta um token extra [CLS], que resume a imagem
   ▼
[CLS][t1][t2] ... [t196]
   │  4. L camadas de encoder:  LayerNorm → autoatenção multi-cabeça → soma residual
   │                            LayerNorm → MLP                       → soma residual
   ▼
saída: [CLS] → classe da imagem   |   tokens dos patches → mapa de características (detecção, segmentação)
```

**O que é a autoatenção.** Cada token gera uma *consulta* (Q), uma *chave* (K) e um *valor* (V). A atenção calcula `softmax(Q·Kᵀ / √d) · V`, ou seja, cada patch "olha" para todos os outros e mistura a informação dos mais relevantes. Isso acontece **desde a primeira camada**, então o ViT capta contexto global, diferente de uma CNN, que só enxerga uma vizinhança local por camada.

**Prós e contras em relação às CNNs:**

| | CNN (ex.: YOLO) | ViT |
|---|---|---|
| Contexto | local, cresce com a profundidade | global desde a 1ª camada |
| Viés indutivo | forte (localidade, invariância a translação) | fraco: precisa de muitos dados ou de bom pré-treino |
| Custo | linear no tamanho da imagem | **quadrático** no número de tokens (cada token olha para todos) |

### Como o ViT entra neste projeto

O ViT está **dentro do detector RF-DETR** (Roboflow, 2025), configurado como abaixo (valores lidos de `RFDETRMediumConfig`):

```
quadro 1920x1080 ─► redimensiona para 576x576
   │
   ▼
BACKBONE: DINOv2 ViT-S (pré-treinado sem rótulos, Oquab et al., 2023)
   patches 16x16 → 36 x 36 = 1.296 tokens; atenção em janelas (num_windows = 2) para baratear o custo quadrático
   extrai características das camadas 3, 6, 9 e 12
   │
   ▼
PROJETOR: junta essas camadas num mapa de características (escala P4, 1/16 da imagem)
   │
   ▼
DECODER DETR: 4 camadas, 300 "consultas de objeto", atenção cruzada deformável
   cada consulta vira uma caixa + uma classe + um score
   treinado com casamento húngaro (uma consulta por objeto) → dispensa NMS
   │
   ▼
caixas (x, y, w, h) + score, por quadro
```

O rastreador entra **depois** do detector. Ele não tem nada de ViT: usa filtro de Kalman, IoU e, no BoT-SORT, compensação do movimento da câmera.

---

## 2. Como o projeto está composto

### 2.1 Visão geral

```
                    ┌──────────────────────────── VALIDAÇÃO DO GT ─────────────────────────────┐
 *_TrackGT.mat ─► [01] conversor ─► data/mot/ (gt.txt)  ─► [02] GT-oráculo / autoteste ─► [05] │
                    └──────────────────────────────────────────────────────────────────────────┘
                                          │ (gabarito)
 vídeo .avi ─► [03] DETECTOR ViT ─► dets/ ─► [04] RASTREADOR ─► results/ ─► [05] AVALIAÇÃO ─► metrics/
                  (RF-DETR)        (cache)    SORT / ByteTrack /             HOTA, MOTA, IDF1
                     ▲                        BoT-SORT ± CMC
                     │                              ▲
                     │                      [06] calibração dos limiares (só validação)
                     │
 *_ObjectGT.mat ─► [02] COCO de treino ─► [02b] subconjunto ─► [07] FINE-TUNING ─► pesos ajustados ao SMD
```

Em uma frase por parte:

| Parte | O que faz |
|---|---|
| **Dados (01, 02, 02b)** | Transformam as anotações do SMD (arquivos MATLAB) nos formatos que o avaliador (MOTChallenge) e o treino (COCO) entendem. |
| **Detector (03)** | Roda o RF-DETR em cada quadro e guarda **todas** as caixas num cache. Roda uma vez só, e todo o resto reaproveita o cache. |
| **Rastreador (04)** | Lê o cache e liga as caixas entre quadros, atribuindo IDs. |
| **Avaliação (05)** | Compara os IDs e caixas do rastreador com o gabarito e calcula as métricas. |
| **Calibração (06)** | Escolhe os limiares de cada rastreador olhando **só** a validação. |
| **Treino (07)** | Ajusta o detector ao domínio marítimo (fine-tuning) com uma classe única, "embarcação". |

**Por que um cache de detecções:** o detector é a parte cara (~4–8 quadros/s no M1), e os rastreadores rodam a milhares de quadros/s. Com o cache, os 4 rastreadores × N configurações recebem **exatamente as mesmas caixas**. A comparação fica justa e cada rodada leva segundos.

### 2.2 Pastas

```
ViT/
├── README.md
├── artigos/              PDFs dos artigos (fora do repositório; links na seção 5)
├── docs/pesquisa/        pesquisa e propostas de metodologia (proposta_viabilidade.md = plano adotado)
├── data/                 fora do repositório: baixar o dataset do Kaggle (abaixo)
│   ├── SMD/              dataset extraído (vídeos .avi + ObjectGT/TrackGT/HorizonGT)
│   ├── smd_gt/           cópia dos 126 .mat de anotação
│   ├── mot/SMD/<seq>/    gabarito no formato MOTChallenge (gt/gt.txt + seqinfo.ini)
│   ├── mot/seqmaps/      listas de vídeos por split (train, val, test, testfull, onboard)
│   └── smd_coco/         imagens + _annotations.coco.json para o fine-tuning
│                         (o treino roda de uma cópia em ~/vit_train/, no disco interno)
├── dets/<detector>/      cache de detecções, um .txt por vídeo
├── results/<det>__<rastreador>__<config>/   saída dos rastreadores, um .txt por vídeo
├── metrics/              métricas (summary.csv, JSONs por rodada, FPS, calibração)
├── configs/              config "calibrada" escolhida na validação
├── runs/                 configs e métricas do fine-tuning (rfdetr_m_ft_s20 = modelo usado; bench_m = teste de 80 imagens);
│                         os pesos .pth/.ckpt ficam fora do repositório (limite de 100 MB do GitHub)
├── reports/figs/         figuras (alinhamento do GT, amostras do COCO, ...)
├── logs/                 logs das rodadas longas
└── scripts/              código (abaixo)
```

**Obter o dataset** (fora do repositório, 5,7 GB): baixe o [Singapore Maritime Dataset no Kaggle](https://www.kaggle.com/datasets/mmichelli/singapore-maritime-dataset) e extraia em `data/SMD/`, de modo que existam `data/SMD/VIS_Onshore/`, `data/SMD/VIS_Onboard/` e `data/SMD/NIR/`. Depois gere o gabarito com `01_trackgt_to_mot.py` e os dados de treino com `02_build_coco.py`. Os pesos ajustados (`checkpoint_best_total.pth`, 134 MB) também não estão no repositório: refaça o treino com `07_train.py` (~88 min no M1).

### 2.3 Scripts em detalhe (na ordem de execução)

Todos rodam de dentro de `scripts/`, com o ambiente `~/.venvs/vit-smd` (Python 3.11), criado a partir do `requirements.txt` na raiz:

```bash
cd scripts
PY=~/.venvs/vit-smd/bin/python
```

#### `smd.py`: configuração comum
Não é executado; os outros scripts o importam. Define os caminhos, a resolução e o FPS dos vídeos, as classes do SMD e a **divisão treino/val/teste por vídeo** de Moosbauer et al. (2019). Vídeos inteiros ficam em um só conjunto, porque quadros vizinhos são quase idênticos e sortear quadros inflaria os resultados.

#### `01_trackgt_to_mot.py`: gabarito de rastreamento
- **Entrada:** `*_TrackGT.mat`, o único arquivo do SMD com **IDs** de objeto.
- **O que faz:**
  - converte cada objeto em uma trilha `frame,id,x,y,w,h,conf,classe,vis`;
  - recorta as caixas aos limites da imagem e descarta as degeneradas;
  - mapeia as classes: as embarcações viram **classe 1** (pontuada) e pássaros/aviões viram **classe 8**, que funciona como *distrator* (detectá-los não conta como erro);
  - usa `seqLength = min(quadros do TrackGT, quadros do vídeo)`, no máximo 600.
- **Saída:** `data/mot/`, `metrics/gt_stats.csv`.

```bash
$PY 01_trackgt_to_mot.py
```

#### `02_gt_oracle.py`: autoteste e teto da associação
- `results/gt_selftest/`: o próprio GT como se fosse saída de rastreador. Avaliado, **tem que dar 100** em tudo; se não der, o avaliador ou o conversor está errado.
- `dets/gt_oracle/`: as caixas do GT como detecções perfeitas, sem ID. Passadas pelos rastreadores, mostram o **melhor resultado possível** de cada um quando o detector é perfeito (experimento E0).

#### `02_build_coco.py`: dados de treino do detector
- **Entrada:** `*_ObjectGT.mat`, que é mais completo que o TrackGT (inclui objetos sem trilha).
- **O que faz:** extrai 1 de cada 10 quadros dos vídeos de treino e de validação e grava JPG + COCO com classe única `vessel`.
- **Saída:** `data/smd_coco/{train,valid,test}`. O `test/` é uma cópia de `valid/` só porque o `rfdetr` pode exigir a pasta; o teste de verdade é o de rastreamento.

#### `02b_subset_coco.py`: subconjunto para o treino curto
- **O que faz:** a partir do `smd_coco`, mantém no treino só 1 de cada 20 quadros (652 imagens, 5.277 caixas); a validação fica igual (171 imagens). Usa hardlinks, então não duplica os JPGs.
- **Por que:** quadros a 10 de distância são quase iguais; com metade das imagens, a época cai pela metade e o mAP quase não muda.

```bash
$PY 02b_subset_coco.py --src ~/vit_train/smd_coco --dst ~/vit_train/smd_coco_s20 --every 20
```

#### `03_detect.py`: detector ViT
- **O que faz:** decodifica o vídeo quadro a quadro, roda o RF-DETR e grava **todas** as caixas com score ≥ 0,05, de todas as classes. O filtro de classe e de score fica para o rastreador, para dar para testar filtros sem rodar o detector de novo.
- **Saída:** `dets/<nome>/<seq>.txt` no formato `frame,-1,x,y,w,h,score,classe,-1,-1` e o tempo por quadro em `metrics/fps_detector.csv`.
- **Retomada:** se o script for interrompido, ele pula os vídeos já concluídos.

```bash
$PY 03_detect.py --name rfdetr_m_zs                                   # zero-shot (pesos COCO)
$PY 03_detect.py --name rfdetr_m_ft --weights ../runs/rfdetr_m_ft_s20/checkpoint_best_total.pth   # ajustado
```

No modelo ajustado a única classe é a `0` (`vessel`), então o `04_` roda **sem** `--classes`.

#### `04_track.py`: rastreadores (a "escada" dos artigos)
Lê o cache, aplica o filtro de classe e de score, roda o rastreador, grava `results/<det>__<rastreador>__<config>/` e já avalia (chama o `05`).

Os rastreadores formam uma escada: cada degrau acrescenta um componente ao anterior, e a diferença entre degraus mede quanto aquele componente vale.

| Degrau | Método | O que acrescenta |
|---|---|---|
| 1 | **SORT** | Filtro de Kalman (prevê onde cada navio estará) + casamento húngaro por IoU. Sem memória: a trilha morre se falhar 1 quadro. |
| 2 | **ByteTrack** | Associação em **dois estágios**: primeiro as detecções de score alto, depois as de score baixo, que só **recuperam** trilhas existentes (não criam novas). Mantém trilhas perdidas por 30 quadros. |
| 3 | **BoT-SORT** (sem CMC) | Kalman com estado (x, y, **w, h**), que se ajusta melhor a cascos longos. |
| 4 | **BoT-SORT + CMC** | **Compensação do movimento da câmera:** estima, por fluxo óptico, como a imagem inteira se moveu e corrige as previsões do Kalman. Feito para a câmera embarcada, que balança. |

```bash
$PY 04_track.py --det rfdetr_m_zs --classes 9 --split test onboard     # 9 = "boat" no COCO
$PY 04_track.py --det gt_oracle --split val test onboard
```

#### `05_eval.py`: avaliação
- **O que faz:** compara uma pasta de `results/` com o gabarito de um split usando o `trackers eval` (Roboflow, paridade com o TrackEval).
- **Métricas:** HOTA, CLEAR (MOTA) e Identity (IDF1).
- **Saída:** um JSON por rodada (por vídeo + agregado) e uma linha em `metrics/summary.csv`.

```bash
$PY 05_eval.py ../results/rfdetr_m_zs__bytetrack__artigo --split test --per-seq
$PY 05_eval.py ../results/rfdetr_m_zs__bytetrack__artigo --split test --threshold 0.3   # sensibilidade
```

#### `06_calibrate.py`: calibração na validação
- **O que faz:** varre o limiar de score τ e o buffer de trilhas perdidas de cada rastreador e escolhe o maior HOTA **na validação**.
- **Por que:** os limiares dos artigos foram calibrados para o detector YOLOX em pedestres, e os scores do RF-DETR têm outra escala. Escolher pela validação e só então rodar o teste evita "ajustar no teste".
- **Saída:** `metrics/calib__<det>.csv` (curva τ × HOTA) e `configs/calibrada__<det>.json`.

```bash
$PY 06_calibrate.py --det rfdetr_m_zs --classes 9
# depois, rodar o teste com os valores escolhidos, por exemplo:
$PY 04_track.py --det rfdetr_m_zs --classes 9 --split test --trackers bytetrack \
    --cfg-name calibrada --set high=0.3 buffer=60 min_score=0.1
```

#### `07_train.py`: fine-tuning do detector
- **O que faz:** ajusta o RF-DETR Medium ao SMD com classe única. No M1, o treino roda no MPS com fp16 misto.
- **Saída:** `runs/<nome>/checkpoint_best_total.pth`, a ser usado no `03_detect.py --weights`.
- **Onde rodar:** o treino lê milhares de imagens; rode-o com os dados e a saída no disco interno (`~/vit_train/`), não no SSD exFAT, e depois copie o melhor checkpoint para `runs/`.

```bash
# rodada usada no trabalho (treino curto: 3 épocas, ~88 min no M1 8 GB)
caffeinate -is $PY -u 07_train.py --model medium --epochs 3 --batch 1 --accum 2 --ckpt-interval 3 \
    --scheduler cosine --dataset ~/vit_train/smd_coco_s20 --out ~/vit_train/runs/rfdetr_m_ft_s20 \
    > ~/vit_train/train_rfdetr_m_ft_s20.log 2>&1

# acompanhar no terminal (progresso, previsão, mAP por época, memória)
$PY monitor_treino.py
```

**Curva do treino curto** (validação, 171 imagens, pesos EMA):

| Época | Passos (lote 2) | mAP50 | mAP50-95 |
|---|---|---|---|
| 1 | ~326 | 0,936 | 0,609 |
| **2** | ~652 | **0,952** | **0,613** ← melhor, é o checkpoint usado |
| 3 | ~978 | 0,949 | 0,598 |

O ganho praticamente satura na 1ª época. Mais épocas, no M1, não compensam o tempo.

#### `08_map_val.py`, `09_figs.py`, `10_exemplo_visual.py` e `run_ft_pipeline.sh`: curva de treino, figuras e rodada pós-treino
- **`08_map_val.py`:** mede o mAP de um checkpoint (ou do zero-shot) nas 171 imagens de validação, sempre com o mesmo avaliador (pycocotools), e grava em `metrics/map_val.csv`.
- **`09_figs.py`:** lê `summary.csv` e `map_val.csv` e gera as figuras de resultado em `reports/figs/`.
- **`10_exemplo_visual.py`:** desenha as caixas e os IDs de uma rodada em dois quadros do mesmo vídeo, lado a lado (`reports/figs/exemplo_rastreio.jpg`). Precisa dos vídeos do SMD.
- **`run_ft_pipeline.sh`:** depois do detector ajustado, roda tudo em sequência: escada de rastreadores (config artigo), calibração, config calibrada no teste, mAP dos checkpoints e o ponto de 80 imagens (~33 min no total).

```bash
caffeinate -is bash run_ft_pipeline.sh > ../logs/ft_pipeline.log 2>&1
$PY 09_figs.py
$PY 10_exemplo_visual.py --run rfdetr_m_ft__botsort__calibrada --seq MVI_1582_VIS --frames 63 303
```

#### `11_video_demo.py`: vídeo do ViT aplicado a um vídeo do SMD
- **Modo ao vivo (`--live`):** carrega o RF-DETR ajustado (`runs/rfdetr_m_ft_s20/checkpoint_best_total.pth`), roda o detector ViT em cada quadro, passa as caixas ao rastreador (configuração calibrada) e grava o vídeo com caixas, IDs, o rastro de 1,5 s de cada navio e um painel com o tempo do detector. ~5 quadros/s no M1: um vídeo de 20 s leva ~3 min.
- **Modo cache (padrão):** desenha uma rodada já salva em `results/<run>/`, em poucos segundos.
- **Saída:** `reports/videos/<seq>__<modo>.mp4` (1280×720, H.264, 30 quadros/s), que abre no PowerPoint, no Keynote e no navegador.

```bash
$PY 11_video_demo.py --live --seq MVI_1582_VIS                          # terra, BoT-SORT
$PY 11_video_demo.py --live --seq MVI_0799_VIS_OB --tracker botsort_cmc   # a bordo, com CMC
$PY 11_video_demo.py --run rfdetr_m_ft__botsort__calibrada --seq MVI_1582_VIS
```

> `trackgt_to_mot.py` é o protótipo original do conversor, mantido só como referência; o que vale é o `01_`.

### 2.4 Divisão dos dados

Só vídeos **VIS** (câmera visível); o NIR fica como trabalho futuro. As contagens abaixo são da classe pontuada (embarcações), geradas pelo `01_`:

| Split | Vídeos | Quadros | IDs | Caixas | Uso |
|---|---|---|---|---|---|
| `train` | 26 | 12.409 | 229 | 98.669 | fine-tuning do detector |
| `val` | 3 (MVI_1469, 1578, 0790_OB) | 1.705 | 19 | 8.978 | calibração e early stopping |
| **`test`** (teste-limpo) | 8 | 3.912 | 82 | 37.545 | **tabela principal** |
| `testfull` | `test` + MVI_1484 + 0797_OB | 5.112 | 87 | 40.112 | tabela secundária (GT com trilhas faltando) |
| `onboard` | MVI_0790, 0797, 0799 (câmera embarcada) | 1.800 | 10 | 1.629 | estudo de caso do CMC |

---

## 3. Variáveis e parâmetros

### 3.1 Dados (`smd.py`, `01_`, `02_`)

| Variável | Valor | Função |
|---|---|---|
| `W`, `H` | 1920, 1080 | Resolução dos vídeos; as caixas são recortadas a esses limites. |
| `FPS` | 30 | Taxa de quadros; os rastreadores a usam para converter "quadros" em tempo. |
| `VAL`, `TEST_CLEAN`, `TEST_FULL`, `ONBOARD` | listas de vídeos | Divisão por vídeo (seção 2.4). |
| `SMD_CLASSES` | 1 Ferry … 10 Other | Classes originais do SMD. |
| `DISTRACTOR_SMD` | {8, 9} | Pessoa nadando e pássaro/avião: viram classe 8 (distrator) no gabarito. |
| `seqLength` | ≤ 600 | Quadros avaliados por vídeo (limite do TrackGT). |
| `--stride` (`02_build_coco`) | 10 | Usa 1 de cada N quadros no treino (quadros vizinhos são quase iguais). |

### 3.2 Detector (`03_detect.py`)

| Parâmetro | Valor | Função |
|---|---|---|
| `--model` | `medium` | Tamanho do RF-DETR (nano, small, medium, large). M = DINOv2 ViT-S. |
| `resolution` | 576 (padrão do M) | Lado da imagem de entrada; 1920×1080 é redimensionado para 576×576. |
| `--shape H W` | opcional, ex.: `576 1024` | Resolução de inferência que preserva a proporção 16:9 (múltiplos de 32). |
| `--threshold` | 0,05 | Score mínimo **guardado no cache**; o rastreador aplica o filtro de verdade. |
| `--classes` (no `04`) | `9` no zero-shot | Mantém só "boat" do COCO. No modelo ajustado há uma classe só. |
| `--weights` | caminho `.pth` | Usa o checkpoint ajustado no lugar dos pesos COCO. |

### 3.3 Rastreadores (`04_track.py`, config "artigo")

| Parâmetro | Função | SORT | ByteTrack | BoT-SORT |
|---|---|---|---|---|
| `min_score` | Piso: detecções abaixo disso são descartadas antes do rastreador. | 0,5 | 0,1 | 0,1 |
| `high_conf_det_threshold` (τ_alto) | Separa detecções "altas" (1º estágio) e "baixas" (2º estágio, só recuperam trilhas). | — | 0,6 | 0,6 |
| `track_activation_threshold` | Score mínimo para **criar** uma trilha nova. | 0,5 | 0,7 | 0,7 |
| `lost_track_buffer` | Quantos quadros uma trilha sem detecção sobrevive antes de ser removida. | 1 | 30 | 30 |
| `minimum_consecutive_frames` | Detecções seguidas para uma trilha virar "confirmada" e ganhar ID na saída. | 3 | 2 | 2 |
| `minimum_iou_threshold` | IoU mínimo para casar uma previsão com uma detecção. | 0,3 | 0,2 | 0,2 / 0,5 / 0,3 ¹ |
| Estado do Kalman | O que o filtro estima. | x1,y1,x2,y2 | x1,y1,x2,y2 | xc,yc,**w,h** |
| `enable_cmc` | Liga a compensação do movimento da câmera. | — | — | `botsort`: não · `botsort_cmc`: sim |
| `cmc_method`, `cmc_downscale` | Como estimar o movimento (fluxo óptico esparso) e com que redução da imagem. | — | — | `sparseOptFlow`, 2 |
| `frame_rate` | Taxa de quadros do vídeo. | 30 | 30 | 30 |

¹ No BoT-SORT os limiares são separados por associação: 1º estágio, 2º estágio e trilhas não confirmadas (padrões do pacote).

**Atalhos de `--set`:** `high=τ` (ajusta τ_alto e põe a ativação em τ + 0,1; no SORT ajusta o filtro de entrada), `buffer=N` e `min_score=x`. Qualquer outro `nome=valor` vai direto para o construtor do rastreador.

### 3.4 Calibração (`06_calibrate.py`)

| Parâmetro | Valor | Função |
|---|---|---|
| `--taus` | 0,1 … 0,7 | Valores de τ testados. |
| `--buffers` | 30, 60 (SORT: 1, 30) | Memória de trilhas perdidas testada. |
| Critério | maior HOTA na validação | O teste não é usado na escolha. |

### 3.5 Treino (`07_train.py`)

Valores da rodada usada no trabalho (os padrões do script estão entre parênteses quando diferem):

| Parâmetro | Valor | Função |
|---|---|---|
| `--dataset` | `smd_coco_s20` (652 imagens de treino) | Conjunto de treino; ver `02b_subset_coco.py`. |
| `--epochs` | 3 (padrão 15) | Passadas completas pelo conjunto de treino. |
| `--batch` × `--accum` | 1 × 2 = lote efetivo 2 (padrão 2 × 8) | Lote 1 foi o único que coube nos 8 GB sem swap; o acúmulo soma os gradientes de 2 imagens antes de cada atualização. |
| `--workers` | 0 | Carrega as imagens no próprio processo; mais workers duplicam memória. |
| `--multi-scale` | `off` | Treina sempre em 576×576. Múltiplas escalas custaram memória demais no M1. |
| `--scheduler` | `cosine` | A taxa de aprendizado cai suavemente até perto de zero no fim; bom para treinos curtos. |
| `--lr` | 1e-4 (encoder ViT: 1,5e-4 com decaimento 0,8 por camada) | Taxa de aprendizado; as camadas iniciais do ViT mudam menos. |
| `early_stopping_patience` | 4 | Para se o mAP da validação não melhorar por 4 épocas (não chegou a agir em 3 épocas). |
| `--ckpt-interval` | 3 (padrão 1) | Cada `.ckpt` completo tem ~535 MB; salvar só no fim poupa o disco interno. O melhor `.pth` (~134 MB) é salvo sempre que o mAP melhora. |
| EMA | ligado (padrão) | Média móvel dos pesos, mais estável que o último passo; é ela que é avaliada e salva. |
| Precisão | fp16 misto (MPS) | Menos memória e mais velocidade. |
| Tempo | ~5 s/passo, 88 min no total | M1 8 GB, com outros programas abertos. |

### 3.6 Avaliação (`05_eval.py`)

| Parâmetro | Valor | Função |
|---|---|---|
| `--threshold` | 0,5 (e 0,3 como sensibilidade) | IoU mínimo para uma caixa prevista contar como acerto (CLEAR e Identity). As caixas do SMD são "frouxas", e por isso também se reporta 0,3, como Moosbauer et al. |
| `class_config` | `mot17` | Pontua a classe 1 e ignora o que cair sobre a classe 8 (distrator). |
| Métricas | CLEAR, HOTA, Identity | Seção 4.2. |

---

## 4. Como ler os resultados

### 4.1 Onde estão

| Arquivo | Conteúdo |
|---|---|
| `metrics/summary.csv` | **A tabela principal:** uma linha por rodada × split × limiar de IoU. |
| `metrics/<rodada>__<split>__iou50.json` | As mesmas métricas **por vídeo**, para achar o vídeo que puxa a média para baixo. |
| `metrics/calib__<det>.csv` | Curva τ × HOTA na validação. |
| `metrics/fps_detector.csv`, `fps_tracker.csv` | Velocidade do detector (ms/quadro) e do rastreador (só o `update()`). |
| `metrics/gt_stats.csv` | Contagens do gabarito por vídeo. |
| `metrics/map_val.csv` | mAP de cada checkpoint nas 171 imagens de validação (curva de treino). |
| `reports/figs/zs_vs_ft_teste.png`, `curva_treino.png` | Figuras de resultado para os slides (geradas pelo `09_figs.py`). |
| `reports/figs/exemplo_rastreio.jpg` | Exemplo visual do rastreamento no MVI_1582 (gerado pelo `10_exemplo_visual.py`). |
| `reports/videos/*.mp4` | Vídeos do detector ViT + rastreador aplicados a vídeos do SMD (gerados pelo `11_video_demo.py`). |
| `apresentacao/Grupo4_ViT_rastreamento_SMD.pptx`, `.pdf` | Apresentação final (19 slides, modelo do Instituto de Computação da UFBA). Os slides 16 e 17 trazem os dois vídeos: no PPTX eles tocam no próprio slide; no PDF o arquivo vai anexado (abre no Adobe Reader) e a imagem do vídeo leva ao MP4 aqui no GitHub. |
| `apresentacao/Grupo4_ViT_rastreamento_SMD_resumida.pptx`, `.pdf` | Versão resumida (12 slides): introdução, objetivos, metodologia (com as tabelas de parâmetros do ViT e do Transformer), resultados (com o significado de cada métrica e o vídeo em terra) e conclusão. |

**Nome da rodada:** `<detector>__<rastreador>__<config>`, por exemplo `rfdetr_m_zs__botsort_cmc__artigo`.

- **Detectores:** `gt_oracle` (caixas perfeitas), `rfdetr_m_zs` (zero-shot, pesos COCO), `rfdetr_m_ft` (ajustado ao SMD, modelo usado) e `rfdetr_m_bench` (ajustado com só 80 imagens, ponto da curva de treino).
- **Configs:** `artigo` (parâmetros dos artigos) e `calibrada` (escolhida na validação).

### 4.2 O que cada métrica mede

Todas vão de 0 a 1 (no CSV) ou de 0 a 100 (%); **maior é melhor**, exceto onde indicado.

| Métrica | Mede | Leitura |
|---|---|---|
| **HOTA** | Equilíbrio entre detectar e manter a identidade: `√(DetA · AssA)`, com média sobre limiares de IoU de 0,05 a 0,95. | **Métrica principal.** |
| **DetA** | Qualidade da detecção: acertos / (acertos + perdidos + falsos). | Baixo → o problema é o **detector**. |
| **AssA** | Qualidade da associação: entre os acertos, quanto cada trilha prevista coincide com uma única trilha real ao longo do tempo. | Baixo → o problema é o **rastreador** (trocas e quebras de ID). |
| LocA | IoU médio das caixas casadas. | Precisão do contorno da caixa. |
| **MOTA** | `1 − (FN + FP + IDSW) / nº de caixas do GT`. Pesa mais a detecção. | Pode ser **negativo** se houver mais erros que objetos. |
| MOTP | Precisão de localização do CLEAR. | — |
| **IDF1** | F1 das identidades: quanto tempo cada navio manteve o ID correto. Pesa mais a associação. | — |
| IDP / IDR | Precisão e revocação das identidades. | — |
| **IDSW** | Trocas de identidade (um navio muda de ID). | **Menor é melhor.** |
| FP (`CLR_FP`) | Caixas previstas onde não há navio. | **Menor é melhor.** |
| FN (`CLR_FN`) | Navios do GT não encontrados. | **Menor é melhor.** |
| MT / ML | Nº de trilhas rastreadas em ≥ 80% (MT) ou ≤ 20% (ML) da vida. | MT alto e ML baixo são bons. |
| Frag | Vezes que uma trilha foi interrompida. | **Menor é melhor.** |

### 4.3 Roteiro de diagnóstico

1. **O autoteste deu 100?** Se não, pare: o avaliador ou o gabarito está errado.
2. **Compare com o GT-oráculo:** ele é o teto. A distância entre o oráculo e o detector real mostra quanto se perde por causa da detecção.
3. **DetA ou AssA?** Com DetA baixo e AssA alto, melhore o detector (fine-tuning, resolução). Com AssA baixo, o rastreador e seus parâmetros (buffer, CMC) é que importam.
4. **FP ou FN?** FN alto: navios pequenos e distantes não detectados, ou τ alto demais. FP alto: τ baixo demais, ou objetos não anotados no GT (veja 4.6).
5. **Abra o JSON por vídeo:** a média de 8 vídeos esconde muito; normalmente um ou dois vídeos difíceis (névoa, muitos alvos pequenos) puxam o resultado.

### 4.4 O que é esperado

**Já medido (14/12):**

- **Autoteste:** HOTA = MOTA = IDF1 = 100 em val, teste e On-board. ✅
- **GT-oráculo:** teto de cada rastreador com detecção perfeita, IoU 0,5.

| Rastreador | Teste (câmera fixa) HOTA | On-board HOTA | On-board IDSW |
|---|---|---|---|
| SORT | 99,0 | 86,2 | 15 |
| ByteTrack | 99,2 | 91,3 | 8 |
| BoT-SORT sem CMC | 99,3 | 86,8 | 12 |
| **BoT-SORT + CMC** | 99,3 | **99,6** | **0** |

**Leitura do oráculo:**
- Com câmera fixa e caixas perfeitas, associar navios é quase trivial (lentos e previsíveis), então ali **o resultado final será decidido pelo detector**.
- Com câmera embarcada, a associação falha mesmo com caixas perfeitas, e o **CMC resolve**: é o principal argumento a favor do BoT-SORT neste dataset.

**Esperado nas próximas rodadas:**

| Experimento | Expectativa |
|---|---|
| Detector zero-shot (COCO "boat") | DetA bem abaixo do oráculo e FN alto. O COCO tem poucos navios pequenos e distantes, e a redução 1920 → 576 deixa a caixa mediana do SMD (107×47 px) com ~32×25 px. Serve como linha de base. |
| Detector ajustado ao SMD | DetA e HOTA maiores que o zero-shot. Se não forem, o zero-shot vira o detector principal e o fine-tuning entra em "limitações". |
| Escada SORT → ByteTrack → BoT-SORT | O SORT tende a ser o pior (sem memória, `max_age=1` gera quebras e trocas de ID). No SMD, ByteTrack e BoT-SORT costumam empatar em câmera fixa; a literatura (DMSORT, 2025) relata HOTA ≈ 72 para os dois, com outro detector e outro protocolo, então **não é comparável diretamente**. |
| CMC | Ganho no On-board e efeito ≈ 0 em câmera fixa. |
| IoU 0,3 × 0,5 | Métricas maiores com 0,3, porque as caixas do GT são frouxas. |
| Calibração | τ_alto calibrado menor que o 0,6 dos artigos, já que os scores do DETR tendem a ser mais baixos que os do YOLOX. |

**Velocidade medida no M1 (8 GB):**
- **Detector RF-DETR M:** ~125–270 ms por quadro (3,7–8 FPS) no MPS, sem otimização para inferência e dividindo a máquina com outras tarefas. O valor por vídeo está em `metrics/fps_detector.csv`.
- **Rastreadores (só o `update()`, CPU):** SORT ~6.600 FPS, ByteTrack ~6.000 FPS e BoT-SORT ~3.300 FPS. Com CMC, cerca de 70 FPS, porque o fluxo óptico é calculado em cada quadro.
- **Gargalo:** a pipeline completa é limitada pelo detector.

### 4.5 Resultados obtidos (15/12)

**Detector sem treino × ajustado ao SMD**, no teste-limpo (8 vídeos, 37.545 caixas), IoU 0,5, limiares calibrados na validação para cada detector. Fonte: `metrics/summary.csv`. Figura: `reports/figs/zs_vs_ft_teste.png`.

| Rastreador | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| SORT | 55,5 → **62,2** | 44,2 → 53,1 | 73,6 → 76,3 | 48,6 → 62,8 | 66,3 → 76,6 | 54 → 36 |
| ByteTrack | 57,0 → **63,4** | 46,3 → 53,4 | 74,2 → 78,6 | 47,5 → 60,0 | 68,0 → 77,4 | 29 → 26 |
| BoT-SORT | 56,5 → **63,9** | 42,8 → 54,3 | 78,2 → 78,8 | 47,6 → 63,2 | 67,3 → 78,1 | 11 → 25 |
| BoT-SORT + CMC | 56,5 → **63,9** | 42,8 → 54,3 | 78,2 → 78,8 | 47,6 → 63,2 | 67,3 → 78,1 | 11 → 25 |

Com a config dos artigos (sem calibrar), o salto é maior: o melhor HOTA vai de 54,4 para 63,9. No `testfull` (10 vídeos), o melhor vai de 58,5 para 64,4.

**Leitura:**

1. **O ganho veio da detecção.** No BoT-SORT, o DetA sobe 11,5 pontos e o AssA fica praticamente igual (78,2 → 78,8). As caixas perdidas (FN) caem de 15.655 para 8.398, quase metade. As falsas (FP) sobem de 4.006 para 5.379; parte delas pode ser navio real sem anotação (seção 4.6). Isso confirma o diagnóstico do oráculo: com câmera fixa, quem decide o resultado é o detector.
2. **O fine-tuning pôs os scores na escala dos rastreadores.** Sem treino, a calibração escolheu τ = 0,4–0,5. Com o detector ajustado, escolheu **τ = 0,6 e buffer 30 para ByteTrack e BoT-SORT, os mesmos valores dos artigos**, então a config calibrada e a dos artigos dão o mesmo resultado. Só o SORT ainda ganha com a calibração (buffer 30 em vez de 1: trocas de ID 118 → 36).
3. **A escada se mantém:** SORT 62,2 < ByteTrack 63,4 < BoT-SORT 63,9. O CMC não muda nada com câmera fixa, como previsto.
4. **On-board (câmera embarcada):** o ajuste quase não altera o HOTA (melhor 62,3 sem treino × 61,6 ajustado). FN cai (383 → 188) e FP sobe (534 → 678), num conjunto pequeno (1.629 caixas) em que um petroleiro não tem trilha no GT. O CMC continua ajudando a associação: BoT-SORT 69,4 → 73,7 de AssA e trocas de ID 8 → 1.
5. **Distância para o teto:** o oráculo chega a 99 de HOTA no teste; o ajustado, a 64. O que falta é detecção (DetA 54), sobretudo de navios pequenos: o mAP de objetos < 32×32 px é 0,03 mesmo após o ajuste.

**Quanto treino × resultado** (figura `reports/figs/curva_treino.png`; mAP nas 171 imagens de validação, todos pelo mesmo avaliador, `08_map_val.py`):

| Treino | Imagens vistas | mAP50 | mAP50-95 | HOTA teste (ByteTrack calibrado) |
|---|---|---|---|---|
| Sem treino (COCO, "boat") | 0 | 0,874 | 0,586 | 57,0 |
| Teste de bancada: 80 imagens × 2 épocas | 160 | 0,869 | 0,563 | 54,9 |
| Treino curto, época 1 | 652 | 0,936 ¹ | 0,609 ¹ | — |
| **Treino curto, época 2 (modelo usado)** | 1.304 | **0,947** | **0,611** | **63,4** |
| Treino curto, época 3 | 1.956 | 0,941 | 0,595 | — |

¹ Valor registrado pelo avaliador do `rfdetr` durante o treino; o checkpoint dessa época não foi guardado. Na época 2, os dois avaliadores diferem em menos de 0,005.

**Leitura:** treinar pouco demais piora. Com 80 imagens o modelo fica abaixo do zero-shot no mAP e no rastreamento (HOTA 54,9 × 57,0; FN 17.431 × 12.019), porque a cabeça de 90 classes do COCO é trocada por uma de 1 classe que ainda não aprendeu. A partir de **1 época sobre ~650 imagens (~30 min no M1)** o mAP50 satura em ~0,94–0,95, e as épocas 2 e 3 quase não acrescentam. O salto de mAP50 na validação parece modesto (0,87 → 0,95), mas no teste vira +6 a +7 pontos de HOTA. Os vídeos de validação são mais fáceis, e o rastreador usa um limiar fixo, que depende de os scores estarem bem calibrados.

**Velocidade do detector ajustado:** 187–232 ms por quadro (~5,2 FPS) no MPS, igual ao zero-shot (`metrics/fps_detector.csv`).

### 4.6 Ressalvas conhecidas do gabarito

- **MVI_1640:** no fim do vídeo, a cabeça de uma pessoa em primeiro plano está anotada como objeto, e vários navios ao fundo não têm caixa.
- **MVI_1448_Haze:** uma lancha em primeiro plano não é anotada nos quadros finais.
- **MVI_0797_OB e MVI_1484:** 39% e 25% das caixas do ObjectGT não têm trilha no TrackGT. Por isso esses vídeos ficam fora do teste principal e só aparecem no `testfull`.
- **On-board:** só 10 IDs; o resultado é um **estudo de caso**, não uma conclusão estatística.

Detecções corretas sobre objetos não anotados contam como **FP**. Parte dos "erros" do detector é erro do gabarito, e é por isso que vale olhar os vídeos.

---

## 5. Referências

- AHARON, N.; ORFAIG, R.; BOBROVSKY, B.-Z. *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*. arXiv:2206.14651, 2022.
- BEWLEY, A. et al. *Simple Online and Realtime Tracking*. ICIP, 2016.
- CARION, N. et al. *End-to-End Object Detection with Transformers* (DETR). ECCV, 2020.
- DOSOVITSKIY, A. et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. ICLR, 2021 (arXiv 2020).
- LUITEN, J. et al. *HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking*. IJCV, 2021.
- MOOSBAUER, S. et al. *A Benchmark for Deep Learning Based Object Detection in Maritime Environments*. CVPR Workshops, 2019.
- OQUAB, M. et al. *DINOv2: Learning Robust Visual Features without Supervision*. TMLR, 2024.
- PRASAD, D. K. et al. *Video Processing From Electro-Optical Sensors for Object Detection and Tracking in a Maritime Environment: A Survey*. IEEE T-ITS, 2017 (Singapore Maritime Dataset).
- ZHANG, Y. et al. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. ECCV, 2022.
- ZHU, X. et al. *Deformable DETR: Deformable Transformers for End-to-End Object Detection*. ICLR, 2021.
- Software: [RF-DETR](https://github.com/roboflow/rf-detr) e [trackers](https://github.com/roboflow/trackers) (Roboflow); dataset no [Kaggle](https://www.kaggle.com/datasets/mmichelli/singapore-maritime-dataset).

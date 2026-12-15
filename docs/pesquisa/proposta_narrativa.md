# Metodologia: Grupo 4, rastreamento de navios com ViT no Singapore Maritime Dataset (SMD)

Disciplina: Reconhecimento, Classificação e Reconstrução 3D no contexto de Smart Ports (Prof. Antonio L. Apolinário Júnior, DCC/IC/UFBA). Alunos: Juvenal e Tarcisio. Prazo: apresentação de resultados em 17/12/2026.

**Legenda**
- **[OBR]**: obrigatório. Sem isso a apresentação não fecha.
- **[REC]**: recomendado. Custa pouco e rende muito na narrativa.
- **[OPC]**: opcional. Só entra se sobrar tempo.
- **[NV]**: depende de um fato **não verificado**. Precisa ser testado antes de virar decisão.
- **[EST]**: estimativa ou extrapolação, não é medida.

---

## 0. A história em uma frase e as perguntas que a guiam

**Frase-tese para os slides:** *"Um Vision Transformer detecta os navios (os olhos) e o BoT-SORT mantém a identidade deles ao longo do tempo (a memória). Testamos quanto cada peça contribui num porto real."*

Hipóteses. Elas organizam o bloco de Resultados: cada uma vira um slide.
- **H1 (ViT):** um detector com backbone ViT pré-treinado (DINOv2), ajustado com cerca de mil quadros do SMD, supera de longe o mesmo modelo usado *zero-shot* (só a classe COCO "boat"). A detecção é o principal gargalo do rastreamento.
- **H2 (ByteTrack):** aproveitar as detecções de score baixo (BYTE) torna o rastreamento mais robusto ao limiar de confiança do detector DETR do que o SORT.
- **H3 (BoT-SORT):** a compensação de movimento de câmera (CMC) ajuda nos vídeos filmados de bordo (*Onboard*) e é neutra na câmera fixa em terra (*Onshore*).
- **H4 (ViT na aparência, opcional):** embeddings genéricos de ViT (DINOv2) no ReID do BoT-SORT trazem ganho pequeno de IDF1 em navios pequenos e distantes.

Se alguma hipótese não se confirmar, isso também é resultado e deve ser dito. Um trabalho recente no SMD (DMSORT, 2025) encontrou ByteTrack e BoT-SORT praticamente empatados (HOTA 72,15 contra 72,13).

---

## 1. Decisões

### 1.1 Método de rastreamento: BoT-SORT como principal; SORT e ByteTrack como degraus de comparação

| Artigo | Papel no trabalho | Por quê |
|---|---|---|
| **BoT-SORT** (Aharon et al., 2022) | **Método principal** | É o único dos três com um espaço para rede de aparência (ReID), onde um ViT pode entrar também na associação. É o único com CMC, necessário no SMD Onboard (barco balançando). Herda o BYTE e usa um Kalman com estado (xc, yc, w, h), que acompanha melhor cascos longos. |
| **ByteTrack** (Zhang et al., 2022) | Degrau intermediário / linha de base forte | Isola o efeito da associação em dois estágios (detecções de score alto e de score baixo). |
| **SORT** (Bewley et al., 2016) | Linha de base clássica | Usa só Kalman, Hungarian e IoU. Mede o "piso". |

As configurações formam uma **escada de componentes**, todas rodando sobre as **mesmas detecções**:

`SORT → ByteTrack (+ detecções de score baixo) → BoT-SORT sem CMC (+ Kalman xywh) → BoT-SORT com CMC → [OPC] BoT-SORT + ReID ViT`

Cada degrau mede a contribuição de um componente.

### 1.2 Onde o ViT entra na pipeline

| Componente | Modelo | É ViT? | Prioridade |
|---|---|---|---|
| **Detector** (os "olhos") | **RF-DETR** (Roboflow): backbone **DINOv2 ViT-S** com atenção em janelas, patches 16×16, mais um decoder DETR com atenção deformável, sem NMS | **Sim.** O backbone é um ViT. Há um pequeno projetor convolucional multiescala e o decoder é transformer. | [OBR] |
| **Aparência / ReID** (a "memória visual") | **DINOv2 ViT-S/14** (`facebook/dinov2-small`): token CLS de 384 dimensões, plugado no BoT-SORT no lugar do FastReID (ResNeSt, uma CNN) do artigo original | **Sim** | [OPC] |
| Associação (Kalman, Hungarian, BYTE, CMC) | Algoritmos dos artigos | Não. São métodos geométricos e probabilísticos, e isso deve ser dito de forma explícita na apresentação. | [OBR] |

Mensagem para o slide: *"Nos três artigos, o rastreador é independente do detector (rastreamento por detecção). O ViT entra exatamente nas duas peças que 'enxergam': o detector e o descritor de aparência."*

Rastreadores ViT de ponta a ponta (TransTrack, TrackFormer, MOTR) aparecem só como trabalhos relacionados. Ficam fora porque o treino é caro e eles não estão entre os artigos indicados.

### 1.3 Detector ViT e planos alternativos

- **Principal: RF-DETR Medium**, pacote `rfdetr[train]==1.13.2` (Apache-2.0, Python ≥ 3.10).
  - Fine-tuning na resolução **768**, que precisa ser múltiplo de 32. Resolução maior importa por causa dos alvos pequenos (ver 5.6).
  - Classe única "objeto marítimo".
  - Treino no **Kaggle com "GPU T4 x2"** (usar 1 GPU). Não usar a P100: o torch 2.15 não publica mais wheels para Pascal.
  - Se der falta de memória ou ficar lento: RF-DETR Small a 640.
- **Por que não RT-DETR / DETR como principal:**
  - RT-DETR e RT-DETRv2 têm **backbone CNN** (HGNetv2 ou ResNet) com encoder e decoder transformer, ou seja, são híbridos.
  - O DETR clássico converge devagar (cerca de 500 épocas).
  - O Grupo 2 já cobre DETR e RT-DETR. O RF-DETR diferencia o grupo e é mais fiel ao "ViT" dos slides (Dosovitskiy, 2020).
- **Plano B (o RF-DETR não instala ou não treina):** **RT-DETR da Ultralytics**.
  - Comando: `RTDETR('rtdetr-l.pt').train(data='smd.yaml', imgsz=960, epochs=30)`, com o dataset no formato YOLO.
  - Detecções salvas em cache do mesmo jeito.
  - Declarar no slide que é **híbrido CNN + transformer** e que a licença é AGPL.
  - A alternativa `.track()` direta no RT-DETR é **[NV]**: o código indica que funciona, mas a documentação não lista o modo Track para RT-DETR.
- **Plano C (garantido, sem treino):** RF-DETR Medium pré-treinado no COCO, filtrando a classe **"boat"** (id 9 no `COCO_CLASSES` do rfdetr; **[NV]** conferir por nome, não por índice).
  - Roda primeiro, no dia 1, e já fornece a linha de base de H1.
  - Sem GPU nenhuma, dá para rodar no M1 via MPS num subconjunto do teste **[NV velocidade]**.
- **Evitar no prazo:** DETR, Deformable DETR, YOLOS, ViTDet (Detectron2) e DEIMv2 (licença não comercial, treino pelo repositório).

### 1.4 Dados: subconjunto, divisão e classes

**Subconjunto:** só **VIS** (Onshore com 36 vídeos com GT e Onboard com 4). O **NIR fica como extra [OPC]**, no papel de teste de generalização para outro domínio.

**Divisão por vídeo, seguindo Moosbauer et al. (2019).** O teste fica igual ao do benchmark SMD-Benchmark: conferi que o JSON de teste VIS tem exatamente estes 10 vídeos.

| Conjunto | Vídeos | Uso |
|---|---|---|
| **Treino** (detector) | Onshore: 1451_Haze, 1452_Haze, 1478, 1479, 1481, 1482, 1583, 1587, 1592, 1609, 1610, 1613, 1614, 1615, 1617, 1619, 1620, 1622, 1623, 1624, 1625, 1644, 1645, 1646 (1584 fica de fora; ver abaixo). Onboard: 0801 e 0799 (truncado em 600 quadros) | Fine-tuning com ObjectGT, **1 quadro a cada 10**: cerca de 1,3 mil imagens **[EST]** |
| **Validação** | 1469, 1578, 0790_OB (primeiros 600 quadros) | Melhor época do detector; calibrar os limiares dos rastreadores |
| **Teste** | 1448_Haze, 1474, 1484, 1486, 1582, 1612, 1626, 1627, 1640, 0797_OB | **Relatado uma única vez.** 5.112 quadros, 88 trilhas, 40.556 caixas no TrackGT |
| NIR teste [OPC] | 1468, 1520, 1521, 1522, 1545, 1548 | Generalização (2.333 quadros, 50 trilhas) |
| Demonstração | Vídeos sem GT, por exemplo Onboard sem GT | Só vídeos qualitativos |

- **Nunca sortear quadros entre treino e teste.** Quadros vizinhos são quase idênticos (94% dos pares consecutivos têm a mesma caixa) e o resultado fica inflado. É o caso do DMSORT, que divide 60/20/20 por quadro, e do MAAT, com mAP50 de 0,988. Vale um slide.
- **Classe única "objeto marítimo"**, como em Moosbauer. Motivos: 7,5% das trilhas trocam de classe e as classes são muito desbalanceadas.
  - Entram as classes 1–7 e 10: Ferry, Buoy, Vessel/ship, Speed boat, Boat, Kayak, Sail boat, Other.
  - **9 (Flying bird/plane)** não entra no treino e vira **distrator** na avaliação.
  - A classe 8 não ocorre no TrackGT.
- **Vídeos com GT de tamanho divergente do vídeo:**
  - 0790_OB: ObjectGT 1010, vídeo 600. Usar os 600 primeiros quadros.
  - 0799_OB: 601 contra 600.
  - 1584: 550 contra 539. Fica fora do treino por precaução.
  - O alinhamento temporal desses vídeos é **[NV]**: conferir com vídeo de sobreposição na etapa E2.

### 1.5 GT de rastreamento com IDs

O SMD **tem IDs**: o `*_TrackGT.mat` traz um elemento `Track(o)` por objeto, e o índice o é o ID. Existe para os 63 vídeos com GT. O ObjectGT **não deve ser usado para IDs**, porque a ordem das linhas muda entre quadros em cerca de 31% dos casos.

Regras do conversor `gt_convert.py`, a partir do protótipo testado `trackgt_to_mot.py`:
1. `frame = f+1`, `id = o+1`. Descartar as linhas só com 0 (antes de o objeto aparecer), só com -1 (depois que ele some) ou com NaN.
2. Recortar as caixas aos limites de 1920×1080 (cerca de 3,2% saem da imagem). Descartar caixas com w < 2 ou h < 2.
3. Colunas no formato MOT: `frame,id,x,y,w,h,1,classe,1`. **Classe 1** para Object ∈ {1..7, 10}; **classe 8 (distractor)** para Object = 9.
4. **Regiões de ignorar [REC]:** em cada quadro avaliado, as caixas do ObjectGT sem trilha correspondente (IoU < 0,5 com todas as caixas do TrackGT) entram como **classe 8**, com IDs únicos acima de 1.000.000.
   - São 3,2% do total, mas 39% em 0797_OB e 25% em 1484, ambos no teste.
   - Sem isso, acertos do detector nesses objetos contam como falso positivo.
   - Variante "estrita" sem essas linhas: flag `--no-ignore`.
5. `seqinfo.ini` com `seqLength` = número de linhas do TrackGT (**máximo de 600**; quadros além disso não são avaliados nem rastreados), `frameRate=30`, `imWidth=1920`, `imHeight=1080`. Seqmap `seqmaps/SMD-test.txt` com o cabeçalho `name`.
6. Mapeamento de quadros: a linha f do .mat (base 1) corresponde ao quadro f−1 do OpenCV (base 0). **[NV]**: conferir no vídeo de sobreposição.

**Se um vídeo ou trecho não tivesse IDs** (por exemplo, quadros depois do 600; não é necessário no protocolo principal): ligar as caixas do ObjectGT entre quadros por Hungarian com IoU ≥ 0,5 (trivial, porque o IoU consecutivo médio é 0,992), inspecionar a linha do tempo de IDs e marcar esse trecho como "GT derivado". Também se pode simplesmente não avaliar esses quadros.

Ressalvas a declarar: 49 saltos suspeitos de ID, concentrados em 1640 (teste), 1469 (validação) e 1545_NIR; e caixas frouxas e "em degraus". Opcional: a flag `--split-jumps` quebra a trilha do GT no salto. Por padrão fica desligada.

### 1.6 Fora do escopo (dizer no slide de limitações)

Rastreamento multiclasse; NIR completo; treinar um ReID específico para navios; rastreadores transformer de ponta a ponta; fundir as caixas do SMD-Plus com os IDs do TrackGT (o SMD-Plus não tem IDs).

---

## 2. Arquitetura da pipeline

```
Vídeo AVI MJPEG 1920x1080 @30fps (SMD VIS)
  │  OpenCV, leitura quadro a quadro (sem extrair JPGs; M1 tem 8 GB)
  ▼
[1] DETECTOR ViT: RF-DETR-M (fine-tuned no SMD)            ← GPU Kaggle T4, roda 1x por vídeo
    redimensiona para 768 → DINOv2 ViT-S (patches 16x16, atenção em janelas)
    → projetor multiescala → decoder DETR deformável (300 queries, sem NMS)
    → caixas + score (classe única), guarda tudo com score ≥ 0,05
  │  CACHE: outputs/dets/<detector>/<seq>.txt   (MOT det: frame,-1,x,y,w,h,score,-1,-1,-1)
  ▼
[2] ASSOCIAÇÃO: BoT-SORT                                    ← CPU do M1, segundos a minutos
    a. Predição Kalman (xc,yc,w,h + velocidades)
    b. CMC: afim estimada por fluxo óptico esparso entre t-1 e t (máscara nas caixas), corrige as trilhas
    c. 1ª associação: detecções com score ≥ τ_alto × trilhas ativas e perdidas; custo IoU
       ([OPC] fusão com ReID ViT: custo = min(d_IoU, d_cos/2))
    d. 2ª associação: detecções com 0,1 < score < τ_alto × trilhas ativas ainda sem par; só IoU
    e. Ciclo de vida: nasce se score ≥ τ_novo; fica "perdida" por até 30 quadros; depois é removida
    (SORT = só c sem a fusão, sem b, d e estado perdido; ByteTrack = c e d com Kalman xyah, sem b)
  │  outputs/tracks/<detector>__<rastreador>__<config>/data/<seq>.txt
  │  (MOT: frame,id,x,y,w,h,1,-1,-1,-1)
  ├──► [3] AVALIAÇÃO: trackers eval (HOTA, CLEAR, Identity) → outputs/metrics/*.json|csv
  └──► [4] VISUALIZAÇÃO: vídeos com IDs e rastros, linha do tempo de IDs → outputs/videos, figures
```

Princípio de engenharia (vale um slide em Implementação): **"detecta uma vez, rastreia N vezes"**. A GPU só é usada para o detector. Todas as variações de rastreador, limiar e CMC rodam offline sobre o mesmo cache. Isso garante uma comparação justa e cabe em 3 dias.

---

## 3. Etapas de desenvolvimento

| # | Etapa | Entregável | Pronto quando | Onde | Prio. |
|---|---|---|---|---|---|
| E0 | Ambiente | `.venv` com Python 3.11 local; notebook no Kaggle com o dataset anexado e GPU T4 | `import trackers, supervision, cv2, scipy` funciona no Mac; no Kaggle, `import rfdetr` funciona e `torch.cuda.is_available()` dá True, **sem o pip trocar o torch** | Mac e Kaggle | OBR |
| E1 | Dados e divisão | `configs/split_moosbauer_vis.yaml`; .mat em `data/raw/smd_gt/`; 13 vídeos de validação e teste no Mac; `tab01_dataset_split.csv` | O script confirma que os quadros do vídeo são ≥ seqLength em todas as sequências de validação e teste | Mac | OBR |
| E2 | GT em formato MOT | `data/mot/SMD-{val,test}/<seq>/{gt/gt.txt, seqinfo.ini}` + seqmaps; `vid00_gt_<seq>.mp4` para 3 sequências (1484, 0797_OB, 0790_OB) | (i) GT avaliado contra GT dá HOTA = MOTA = IDF1 = 100; (ii) um arquivo de predição só com as caixas de ignorar dá FP = 0; (iii) a sobreposição está visualmente alinhada | Mac | OBR |
| E3 | Dataset COCO do detector | `smd_coco/{train,valid,test}/_annotations.coco.json` + JPGs (1 a cada 10 quadros) | Contagens de imagens e caixas registradas; 5 imagens sorteadas com as caixas desenhadas corretamente | Kaggle | OBR |
| E4 | Linha de base zero-shot (Plano C) | `outputs/dets/rfdetr_m_coco/<seq>.txt` para as 13 sequências de validação e teste | Arquivos baixados para o Mac, com número de detecções por quadro plausível | Kaggle | OBR |
| E5 | Fine-tuning do RF-DETR | `checkpoint_best_total.pth`, log e curva de treino (`fig07_curva_treino.png`) | Teste rápido de 1 época sem erro; depois a rodada completa com mAP50 na validação acima do zero-shot | Kaggle (Save & Run All) | OBR |
| E6 | Cache e métricas do detector ajustado | `outputs/dets/rfdetr_m768_smd/<seq>.txt`; `tab02_deteccao.csv` | mAP50, mAP50-95, APsmall e P/R no τ escolhido, para zero-shot e para o modelo ajustado | Kaggle | OBR |
| E7 | Executor de rastreadores | `src/smdtrack/track.py` + `configs/trackers.yaml` (C1 e C2) | Um comando reproduz qualquer execução; saída MOT válida, sem ID repetido no mesmo quadro | Mac | OBR |
| E8 | Avaliação | `src/smdtrack/evaluate.py` → `tab03_rastreamento_teste.csv` (agregado) e `tab04_por_video.csv` | A tabela da escada sai para C1 e C2 | Mac | OBR |
| E9 | Calibração na validação (C2) | Parâmetros escolhidos e documentados em `configs/trackers.yaml` | Escolha pelo HOTA na validação; o teste roda **uma vez** com C2 | Mac | OBR |
| E10 | Ablações baratas | Oráculo (`fig09`), varredura de τ (`fig10`), CMC ligado/desligado e movimento de câmera (`fig11`) | Figuras geradas a partir dos CSVs | Mac | REC |
| E11 | ReID com ViT (DINOv2) | `src/smdtrack/reid_vit.py`, linha extra na tab03 | Roda nas 10 sequências de teste; IDF1 e IDSW comparados com BoT-SORT sem ReID | Kaggle ou Mac (MPS) | OPC |
| E12 | CNN × ViT | `tab07_cnn_vs_vit.csv` | det.txt do YOLO (Grupo 3 ou nosso) rodado com os mesmos rastreadores | Mac | OPC |
| E13 | FPS | `tab05_fps.csv` | Protocolo da seção 5.5 seguido | Kaggle e Mac | OBR |
| E14 | Material visual | `vid01`, `vid02`, `fig02`, `fig03`, `fig12`, `fig13` (seção 7) | Vídeos em H.264 de 960×540 e no máximo 30 s tocando no software de slides | Mac | OBR (vid01) / REC |
| E15 | Slides e ensaio | Arquivo de slides + PDF de reserva + vídeos locais | Ensaio cronometrado; os números do slide batem com os CSVs | Mac | OBR |

### Trechos de código essenciais

Os nomes de API foram conferidos em documentação e wheels pelos pesquisadores, mas **não executados [NV]**. Conferir com `help()` ou `--help`.

**Fine-tuning (Kaggle, E5):**
```python
from rfdetr import RFDETRMedium
model = RFDETRMedium(resolution=768)            # múltiplo de 32 [NV: parâmetro no construtor]
model.train(dataset_dir="/kaggle/working/smd_coco",   # train/ valid/ test/ com _annotations.coco.json
            epochs=30, batch_size=4, grad_accum_steps=4, lr=1e-4,
            output_dir="/kaggle/working/rfdetr_m768")   # early stopping, EMA e best checkpoint já vêm por padrão
```

**Cache de detecções (E4/E6):** o OpenCV entrega BGR, então converter com `frame[..., ::-1]` se o `predict` esperar RGB **[NV]**.
```python
d = model.predict(frame_rgb, threshold=0.05)          # -> sv.Detections
for (x1, y1, x2, y2), s in zip(d.xyxy, d.confidence):
    fh.write(f"{fid},-1,{x1:.1f},{y1:.1f},{x2-x1:.1f},{y2-y1:.1f},{s:.4f},-1,-1,-1\n")
```

**Laço de rastreamento (E7):**
```python
from trackers import SORTTracker, ByteTrackTracker, BoTSORTTracker
trk = BoTSORTTracker(frame_rate=30, lost_track_buffer=30, high_conf_det_threshold=0.6,
                     track_activation_threshold=0.7, enable_cmc=True, cmc_method="sparseOptFlow")
for fid in range(1, seq_len + 1):                 # só até o seqLength do TrackGT
    ok, frame = cap.read()
    d = dets.get(fid, sv.Detections.empty()); d = d[d.confidence >= 0.1]   # piso do BYTE
    out = trk.update(d, frame=frame)
    for (x1, y1, x2, y2), tid in zip(out.xyxy, out.tracker_id):
        if tid < 0: continue                      # trilha não confirmada [NV: convenção do pacote]
        res.write(f"{fid},{tid},{x1:.1f},{y1:.1f},{x2-x1:.1f},{y2-y1:.1f},1,-1,-1,-1\n")
```
No SORT, filtrar antes `d.confidence >= τ_alto`, porque o SORT original não usa detecções fracas. O BoT-SORT sem CMC usa `enable_cmc=False`.

**ReID com ViT (E11, OPC):** a classe implementa o protocolo `extract_embeddings(detections, frame) -> (N, D)`.
```python
class DinoV2ReID:
    def __init__(self, device="cuda"):
        self.m = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval(); self.dev = device
        self.mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    @torch.no_grad()
    def extract_embeddings(self, detections, frame):
        if len(detections) == 0: return np.zeros((0, 384), np.float32)
        H, W = frame.shape[:2]; crops = []
        for x1, y1, x2, y2 in detections.xyxy.astype(int):
            px, py = (x2 - x1) // 10, (y2 - y1) // 10            # 10% de contexto
            crops.append(cv2.resize(frame[max(0, y1-py):min(H, y2+py), max(0, x1-px):min(W, x2+px)], (224, 224)))
        x = torch.from_numpy(np.stack(crops)[..., ::-1].copy()).permute(0, 3, 1, 2).float().to(self.dev) / 255
        z = self.m(pixel_values=(x - self.mean) / self.std).last_hidden_state[:, 0]   # token CLS
        return torch.nn.functional.normalize(z, dim=1).cpu().numpy()
# trk = BoTSORTTracker(..., reid_model=DinoV2ReID(), reid_config=ReIDConfig(appearance_threshold=0.25, proximity_threshold=0.5))
```

**Avaliação (E8):**
```bash
trackers eval --gt_dir data/mot/SMD-test --predictions_dir outputs/tracks/rfdetr_m768_smd__botsort_cmc__C2/data \
  --seqmap data/mot/seqmaps/SMD-test.txt --metrics '[CLEAR,HOTA,Identity]' --threshold 0.5 \
  --output outputs/metrics/rfdetr_m768_smd__botsort_cmc__C2.json      # [NV] conferir sintaxe com --help
```

### Cronograma dia a dia

Pontos de decisão (*go/no-go*) em **negrito**. Sugestão de divisão: **Pessoa A** cuida de dados, GT, rastreamento, avaliação e figuras no Mac; **Pessoa B** cuida do Kaggle (detector, caches, FPS, ReID) e dos vídeos. Os dois fazem os slides.

**14/12, noite (hoje, 1–2 h, preparação)**
- [OBR] Copiar para o projeto os .mat e o protótipo que estão no scratchpad, que pode ser apagado:
  `mkdir -p /Users/juvenalbruno/Desktop/ViT/data/raw/smd_gt /Users/juvenalbruno/Desktop/ViT/src/smdtrack && cp /tmp/scratchpad/smdgt/*.mat /Users/juvenalbruno/Desktop/ViT/data/raw/smd_gt/ && cp /tmp/scratchpad/scripts/trackgt_to_mot.py /Users/juvenalbruno/Desktop/ViT/src/smdtrack/`
  Lá também já existem 6 vídeos baixados, em .zip, em `/tmp/scratchpad/smdvid/`, entre eles 1484 (teste) e 0790_OB (validação).
- [OBR] E0 local com `uv`, Python 3.11.
- [OBR] Criar o notebook no Kaggle: GPU T4 x2, dataset `mmichelli/singapore-maritime-dataset` anexado. Rodar `!python --version`, `torch.__version__` e `!ls /kaggle/input` (o caminho de montagem é **[NV]**).
- [REC] Mensagem ao Grupo 3 propondo o mesmo protocolo: mesma divisão, mesmo GT, mesmo avaliador e troca de det.txt.

**15/12 (Dia 1): dados e pipeline de ponta a ponta com o detector zero-shot**
- Manhã:
  - E1 e E2 no Mac, incluindo os testes de sanidade do avaliador.
  - E3 no Kaggle.
- Tarde:
  - E4 (detecções zero-shot de validação e teste). **Até as 14h o RF-DETR precisa estar instalado no Kaggle; se não estiver, mudar para o Plano B (RT-DETR da Ultralytics) ou para o Colab.**
  - E5: teste de 1 época e depois a rodada completa em modo *Save & Run All (Commit)*, que roda sem o navegador aberto.
- Noite:
  - E7 e E8 com as detecções zero-shot. **Marco 1: tabela da escada completa (SORT, ByteTrack, BoT-SORT com e sem CMC) com o detector zero-shot.** Esse marco garante a apresentação.
  - [REC] `vid00_gt`, figura de patches do ViT (`fig02`).

**16/12 (Dia 2): detector ajustado, experimentos e material visual**
- Manhã:
  - **Às 10h, checar o fine-tuning. Se não terminou, usar o melhor checkpoint parcial; se não houver nenhum, seguir com o Plano C (seção 6).**
  - E6 (detecções e mAP no teste), E13 (FPS na T4).
  - E9: calibrar C2 na validação.
  - E8: rodar o teste com C1 e C2.
- Tarde:
  - E10: oráculo, varredura de τ, CMC e movimento de câmera.
  - [OPC] E11 (ReID ViT), [OPC] E12 (CNN × ViT).
- Noite:
  - E14: `vid01` e `vid02`, linha do tempo de IDs, galeria de falhas.
  - E15: rascunho dos slides.
  - **23h: congelar os resultados. Nenhum experimento novo depois disso.**

**17/12, manhã (apresentação)**
- Só ensaio, cronometragem e conferência dos números dos slides contra os CSVs.
- Reserva: PDF dos slides, vídeos em arquivo local e GIF como alternativa.
- Se o plano mostrado em 10/12 for diferente deste, incluir 1 slide "o que mudou e por quê".

---

## 4. Ambiente e estrutura do repositório

**Mac (M1, 8 GB).** O Python 3.9.6 do sistema não serve: rfdetr, trackers e supervision 0.33 exigem ≥ 3.10, e transformers 5 exige ≥ 3.11.
```bash
brew install uv            # ou: curl -LsSf https://astral.sh/uv/install.sh | sh
cd /Users/juvenalbruno/Desktop/ViT && uv venv -p 3.11 .venv && source .venv/bin/activate
uv pip install "trackers==2.7.1" "supervision==0.33.4" opencv-python scipy numpy pandas matplotlib tqdm torch transformers
# [OPC] conferência cruzada: uv pip install trackeval==1.3.0   (fork já corrigido para NumPy ≥ 1.24)
```
No Mac: conversão de GT, rastreamento, avaliação, figuras e vídeos. Os quadros são lidos em streaming, sem extrair JPGs. **Não treinar no MPS**: há risco de faltar o backward do `grid_sample` **[NV]**.

**Kaggle (GPU T4):**
```bash
!pip install -q "rfdetr[train]==1.13.2" "supervision==0.33.4" "trackers==2.7.1"
# antes e depois: python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
**[NV]**: compatibilidade com a imagem atual do Kaggle. Se o pip trocar o torch, reinstalar a versão original ou fixá-la. Salvar tudo em `/kaggle/working` (limite de 20 GB) e baixar `outputs/dets/` e os checkpoints. Cota de cerca de 30 h de GPU por semana; o plano usa cerca de 2–3 h **[EST]**.

**Estrutura**, na raiz `/Users/juvenalbruno/Desktop/ViT/`, que já contém `artigos/`. Recomenda-se `git init` com um repositório privado, para sincronizar com o Kaggle (`git clone`) e entre a dupla.
```
ViT/
├── artigos/                       (já existe: SORT, ByteTrack, BoT-SORT, ViT)
├── README.md   requirements.txt   .gitignore   (data/ e outputs/ grandes ficam fora do git)
├── configs/
│   ├── split_moosbauer_vis.yaml   (listas de treino/val/teste e NIR opcional)
│   └── trackers.yaml              (C1 = padrões dos artigos; C2 = calibrada na validação)
├── data/
│   ├── raw/smd_gt/*.mat           raw/videos/*.avi (só validação e teste no Mac)
│   ├── coco/{train,valid,test}/   (gerado no Kaggle)
│   └── mot/SMD-{val,test}/<seq>/{gt/gt.txt,seqinfo.ini}   mot/seqmaps/SMD-{val,test}.txt
├── src/smdtrack/
│   ├── gt_convert.py   (TrackGT→MOT com regiões de ignorar; ObjectGT→COCO)
│   ├── detect.py       (RF-DETR → cache det.txt; também mede o FPS do detector)
│   ├── track.py        (SORT | ByteTrack | BoT-SORT ±CMC ±ReID, lendo configs/trackers.yaml)
│   ├── reid_vit.py     (DinoV2ReID)
│   ├── evaluate.py     (trackers eval → CSV/JSON; tabelas agregadas e por vídeo)
│   ├── viz.py          (vídeos com IDs e rastros, linha do tempo de IDs, figuras do ViT)
│   └── fps.py
├── notebooks/  01_kaggle_dataset_e_treino.ipynb   02_kaggle_cache_e_fps.ipynb
├── outputs/    dets/<detector>/   tracks/<det>__<trk>__<cfg>/data/   metrics/   figures/   videos/
└── docs/metodologia.md            (este documento)
```
Reprodutibilidade: cada execução grava `config.json` (parâmetros, versões do `pip freeze` e semente) dentro da própria pasta em `outputs/tracks/...`.

---

## 5. Avaliação

### 5.1 Métricas

**Rastreamento** (TrackEval/MOTChallenge, IoU 0,5):
- **HOTA** (principal) = média sobre α ∈ {0,05; …; 0,95} de √(DetA·AssA). Mais DetA, AssA e LocA.
- **MOTA** = 1 − (FN+FP+IDSW)/GT.
- **IDF1** = 2·IDTP/(2·IDTP+IDFP+IDFN).
- IDSW, FP, FN, MT, ML, Frag e FPS.

Para o slide: a MOTA pesa mais a detecção, a IDF1 pesa mais a identidade e a HOTA equilibra as duas.

**Detecção** (classe única, quadros de teste com amostragem 1/10, padrão COCO): mAP50, mAP50-95, **APsmall** (área < 32²), e P/R/F1 no τ usado pelo rastreador.
- [OPC] F-score máximo com IoU 0,3 e 0,5, como contexto para o 0,875 de Moosbauer.
- [OPC] Avaliar no JSON de teste do SMD-Benchmark (2.618 imagens), que segue o protocolo do benchmark. A indexação dos nomes de quadro é **[NV]**.

**Ferramenta:** `trackers eval`. O preset padrão `mot17` pontua só a classe 1 e trata a 8 como distrator, o que é coerente com o nosso GT. Testes de sanidade em E2. [OPC] Conferir uma execução com o TrackEval (`DO_PREPROC=True`, GT na classe 1, saída do rastreador com classe −1). Que o tratamento de distratores do `trackers eval` seja igual ao do TrackEval é **[NV]**: o teste (ii) de E2 confirma. Se falhar, usar o GT estrito e relatar o agregado com e sem 0797_OB e 1484.

### 5.2 Linhas de base

1. **SORT** (piso clássico).
2. **Detector zero-shot** (RF-DETR COCO "boat").
3. **Oráculo**: o GT usado como detecção, com score 1. É o teto da associação.
4. [OPC] **YOLO** (det.txt do Grupo 3 ou nosso).
5. Literatura **só como contexto, não comparável**: DMSORT tem HOTA de cerca de 72 com ByteTrack e MAAT de cerca de 43, com protocolos e GT diferentes; SMD-Plus tem YOLOv5-S com mAP50 de 0,772 no SMD original (objeto contra fundo), em outra divisão.

### 5.3 Experimentos

| ID | Pergunta | Varia | Fixo | Conjunto | Saída | Prio. |
|---|---|---|---|---|---|---|
| X1 (H1) | O fine-tuning do ViT compensa? | zero-shot × ajustado | ByteTrack e BoT-SORT em C2 | teste | tab02, linhas na tab03 | OBR |
| X2 | Escada de componentes | SORT → ByteTrack → BoT-SORT sem CMC → com CMC | detecções do RF-DETR ajustado; C1 e C2 | teste | tab03, tab04, fig09 | OBR |
| X3 | Quanto do erro vem do detector? | detecções oráculo | os 4 rastreadores | teste | barra extra na fig09 | REC |
| X4 (H2) | Robustez ao limiar (repete o argumento do ByteTrack) | τ_alto ∈ {0,1 … 0,7} | SORT × ByteTrack | validação (e teste como figura) | fig10 HOTA/IDF1 × τ | REC |
| X5 (H3) | Câmera em movimento | CMC ligado/desligado; Onshore × Onboard (0790+0797) | BoT-SORT C2 | val+teste | fig11, tab06 | REC |
| X6 (H4) | ViT na aparência | ReID desligado × DINOv2 ViT-S/14 | BoT-SORT C2 com CMC | teste | linha na tab03 | OPC |
| X7 | CNN × ViT | detector YOLO × RF-DETR | rastreadores C2 | teste | tab07 | OPC |
| X8 | Caixas frouxas | limiar de avaliação 0,3 (CLEAR e Identity) | — | teste | apêndice | OPC |
| X9 | Generalização | — (detector treinado em VIS) | — | NIR teste | linha | OPC |

Para X5, há um diagnóstico barato que também serve de figura: a **magnitude média da translação estimada pelo CMC** por vídeo, Onshore contra Onboard. Ela confirma ou refuta a hipótese de que as câmeras Onshore são fixas **[NV]**.

### 5.4 Configurações dos rastreadores

**C1: padrões dos artigos**

| | SORT | ByteTrack | BoT-SORT |
|---|---|---|---|
| Filtro de score na entrada | ≥ 0,5 (como no artigo) | ≥ 0,1 | ≥ 0,1 |
| Limiar alto / nova trilha | — / min_hits = 3 | 0,6 / 0,7 | 0,6 / 0,7 |
| Associação | IoU ≥ 0,3 | match 0,8 (IoU ≥ 0,2) | match 0,8 (IoU ≥ 0,2) |
| Buffer de trilhas perdidas | **1 quadro** (max_age = 1) | 30 | 30 |
| Kalman | x, y, s, r | x, y, a, h | x, y, w, h |
| CMC / ReID | — / — | — / — | sparseOptFlow / desligado (OPC: DINOv2) |

Os padrões do pacote `trackers` são diferentes dos artigos (por exemplo, o SORT dele tem buffer de 30). Por isso todos os valores devem ficar explícitos em `configs/trackers.yaml`.

**C2: calibrada na validação**
- Grade pequena: τ_alto ∈ {0,3; 0,4; 0,5; 0,6; 0,7}, τ_novo = τ_alto + 0,1, buffer ∈ {30, 60, 90} quadros (1–3 s, já que navios são lentos), mínimo de quadros consecutivos ∈ {2, 3}.
- Os mesmos valores compartilhados entre ByteTrack e BoT-SORT, para a escada ser justa.
- Escolha pelo HOTA na validação.
- Para apoiar a escolha de τ, gerar a figura `fig08_scores_tp_fp.png`: histograma dos scores do DETR separando verdadeiros e falsos positivos.

### 5.5 Como medir FPS

O FPS é medido em três partes, sempre declarando hardware, precisão, resolução e batch = 1.
1. **Detector:**
   - T4 do Kaggle, PyTorch FP32 (FP16 se o rfdetr suportar **[NV]**), resolução usada.
   - 20 iterações de aquecimento e 300 quadros cronometrados, já carregados em RAM (sem contar a decodificação).
   - `torch.cuda.synchronize()` antes e depois de cada medida.
   - Relatar média, p50 e p95 em ms, e FPS = 1000/média. Medir o zero-shot e o ajustado.
2. **Rastreador:**
   - Tempo de `update()` por quadro com `time.perf_counter()`, na CPU do M1 com 1 thread, sobre o cache.
   - Separado para SORT, ByteTrack, BoT-SORT sem CMC, BoT-SORT com CMC (o fluxo óptico em 1080p com downscale 2 entra aqui) e, se houver, com ReID (inclui a inferência do DINOv2).
3. **Pipeline completa:** tempo de relógio de um vídeo de teste no Kaggle, incluindo a decodificação MJPEG.

Tabela `tab05_fps.csv`: componente | hardware | precisão | resolução | ms (média/p50/p95) | FPS. Comparar só dentro do nosso hardware, nunca com o FPS dos artigos.

### 5.6 Cuidados de validade

- O teste tem só 88 trilhas, então diferenças de poucos IDSW não são significativas. Mostrar sempre a tabela **por vídeo** e as figuras qualitativas.
- **Alvos pequenos:** 42% das caixas têm menos de 4.000 px² e 13,6% são menores que 32×32 em 1920×1080.
  - Com redimensionamento para 768×768 (a forma do redimensionamento é **[NV]**), uma caixa de 4.000 px² fica com cerca de 2×2 patches de 16 px.
  - As menores ocupam menos de 1 patch de largura.
  - Isso é um argumento concreto para a escolha da resolução e para explicar as falhas.
- O teste é relatado **uma única vez**, com C2 fixada na validação.

---

## 6. Riscos e mitigação

| Risco | Sinal | Mitigação |
|---|---|---|
| **O fine-tuning não termina a tempo** | Sem checkpoint às 10h de 16/12 | Ver os níveis abaixo |
| O `pip` quebra o torch no Kaggle; rfdetr incompatível **[NV]** | Erro de import ou CUDA | Fixar a versão do torch; usar o Colab T4; Plano B (Ultralytics RT-DETR) |
| Sem cota ou fila de GPU | Sessão não inicia | Colab; zero-shot no MPS do M1 com 3 vídeos de teste |
| GT desalinhado (0790, 0799, 1584) **[NV]** | Sobreposição deslocada em vid00 | Excluir o vídeo do treino; avaliar 0790 só se o vídeo de sobreposição estiver ok |
| Objetos sem trilha no GT inflam o FP (0797 com 39%, 1484 com 25%) | FP muito alto nesses vídeos | Regiões de ignorar (classe 8); variante estrita com e sem esses vídeos |
| Saltos de ID no GT (1640, 1469) | IDSW concentrado no vídeo | Declarar na tabela por vídeo; [OPC] `--split-jumps` |
| O avaliador ignora o distrator ou só aceita pedestre | Testes de sanidade de E2 falham | GT estrito na classe 1; [OPC] TrackEval do fork 1.3.0 com `DO_PREPROC` |
| API do `trackers` diferente do esperado **[NV]** | Erro de assinatura | SORT pelo `sort.py` original (arquivo único, lê det.txt); ByteTrack e BoT-SORT via Ultralytics `botsort.yaml`/`bytetrack.yaml` ou BoxMOT |
| CMC falha na água (poucos pontos-chave) | CMC sem ganho ou piorando | É resultado legítimo (o próprio artigo admite a limitação); mostrar fig11 |
| ReID genérico não ajuda | IDF1 igual ou pior | Apresentar como resultado negativo bem explicado (recortes minúsculos) |
| Memória do M1 (8 GB) | Swap ou travamento | Leitura em streaming; vídeos de saída em 960×540; nada de extrair quadros localmente |
| O Grupo 3 não alinha o protocolo | Sem det.txt deles | X7 continua opcional; nada no plano principal depende disso |
| Questionamento "RF-DETR é ViT?" ou sobreposição com o Grupo 2 | — | Slide com a arquitetura: o backbone é DINOv2 ViT, diferente do RT-DETR (CNN); o foco do Grupo 4 é a associação |
| Escopo cresce e o tempo estoura | Marco 1 não sai em 15/12 | Cortar todos os OPC; congelar às 23h de 16/12 |

**Plano em níveis, caso o fine-tuning não termine:**
- **Nível A (ideal):** RF-DETR ajustado e os experimentos X1 a X5.
- **Nível B:** usar o checkpoint da melhor época já concluída, mesmo com poucas épocas, e declarar o número de épocas. O nome do arquivo de checkpoint por época é **[NV]**. Reduzir para Small a 640 e 10–15 épocas se precisar reiniciar.
- **Nível C:** zero-shot (COCO "boat") mais oráculo. A escada de rastreadores fica completa e independente do detector. A narrativa vira "o gargalo é o detector: o oráculo mostra o teto, o zero-shot mostra o piso". O Marco 1 garante esse nível já em 15/12.
- **Nível D (sem GPU):** zero-shot no MPS do M1 em 3 vídeos de teste (1474, 1626 e 0797_OB), mais o oráculo em todos.

---

## 7. Mapeamento para a apresentação

Sugestão de cerca de 18 slides; a duração é **[NV]**, supondo 15–20 min.

### Introdução (3–4 slides)
1. **Motivação Smart Ports:** monitoramento de tráfego, segurança e ocupação de berços exigem a *identidade* de cada navio ao longo do tempo. Figura `fig01_smd_mosaico.png`: quadros Onshore, Onboard, névoa e NIR com as caixas do GT.
2. **O problema de MOT no mar:** detectar, associar e manter o ID. Desafios: alvos pequenos e distantes, reflexos e ondas, névoa, câmera balançando, oclusão entre navios. Um exemplo de troca de ID.
3. **ViT em 1 slide:** Dosovitskiy (2020), "16×16 words". Figura `fig02_vit_patches_smd.png`: quadro do SMD redimensionado para 768 com a grade de patches e zoom num navio distante de cerca de 1–2 patches. Contexto global (autoatenção) contra local (CNN), retomando a tabela YOLO × ViT do professor. [REC] `fig03_dinov2_pca.png`: PCA em 3 componentes dos tokens de patch do DINOv2-small sobre o quadro, para mostrar "o que o ViT enxerga". É ilustrativo: o DINOv2 de patch 14 é a base do backbone do RF-DETR.
4. **Objetivo e hipóteses H1–H4**, mais a frase-tese.

### Metodologia (4–5 slides)
5. **Rastreamento por detecção e onde entra o ViT:** diagrama da seção 2 com os blocos ViT destacados (detector e ReID).
6. **Os três artigos como escada:** tabela componente × SORT/ByteTrack/BoT-SORT (modelo de movimento, associação, uso das detecções de score baixo, CMC, ReID, ciclo de vida).
7. **BoT-SORT em detalhe:** BYTE em dois estágios, CMC (afim por fluxo óptico) e fusão IoU–ReID min(d_IoU, d_cos).
8. **Detector RF-DETR:** DINOv2 ViT e decoder DETR sem NMS; por que não o RT-DETR (backbone CNN) nem o DETR (converge devagar).
9. **Dados e protocolo:** números do SMD, TrackGT com IDs, divisão por vídeo de Moosbauer (`tab01`), classe única, regiões de ignorar, métricas (fórmulas de HOTA, MOTA e IDF1).

### Implementação (3–4 slides)
10. **Stack e ambiente:** Kaggle T4 para o detector, M1 para rastreamento e avaliação. "Detecta uma vez, rastreia N vezes". Estrutura do repositório.
11. **Conversão do GT:** figura `fig06_gt_conversao.png` (Track(o).BB com 0 e −1 virando gt.txt). Testes de sanidade (GT × GT = 100). Problemas encontrados no dataset (limite de 600 quadros, trilhas faltando, saltos de ID). Isso mostra rigor.
12. **Fine-tuning:** tamanho do dataset, hiperparâmetros e `fig07_curva_treino.png`. Trecho de código de 5 linhas.
13. **Configurações C1 e C2:** tabela da seção 5.4 e `fig08_scores_tp_fp.png`.

### Resultados (5–6 slides)
14. **Detecção (H1):** `tab02` com zero-shot × ajustado (mAP50, mAP50-95, APsmall) e exemplos qualitativos.
15. **Rastreamento:** `tab03` (HOTA, DetA, AssA, MOTA, IDF1, IDSW, FP, FN) e `fig09_hota_escada.png`, com barras de DetA e AssA por rastreador e a barra do oráculo.
16. **Ablações:** `fig10_tau_sweep.png` (H2), `fig11_cmc_onshore_onboard.png` (H3) e, se houver, a linha do ReID ViT (H4).
17. **Qualitativo:** **`vid02_sort_vs_botsort_<seq>.mp4`**, lado a lado com IDs, rastros e contador de IDSW. Escolher a sequência de forma automática: a de maior diferença de IDSW entre SORT e BoT-SORT. Mais `fig12_timeline_ids_<seq>.png` (eixo y = trilha do GT, cor = ID predito; mudança de cor = troca de ID, lacuna = perda) e `fig13_falhas.png` (alvos pequenos, reflexo, névoa).
18. **Eficiência, discussão e conclusão:**
    - `tab05_fps`.
    - "Revisitando a tabela YOLO × ViT do professor com os nossos números": o pré-treino DINOv2 viabilizou o ajuste com cerca de mil imagens; velocidade medida.
    - Limitações: GT, alvos pequenos, literatura não comparável.
    - Trabalhos futuros: caixas do SMD-Plus, ReID treinado em navios, MOTR/TrackFormer, NIR.

**Artefatos de maior impacto, em ordem de prioridade:**
1. `vid02` lado a lado [OBR se possível; o mínimo é `vid01_botsort_<seq>.mp4`].
2. `fig09` com o oráculo [OBR/REC].
3. `fig02`/`fig03` "o ViT olhando o porto" [REC].
4. `fig12` linha do tempo de IDs [REC].
5. `fig10` varredura de τ [REC].
6. `fig11` movimento de câmera [REC].

Vídeos renderizados com `supervision` (BoxAnnotator, LabelAnnotator com "#id", TraceAnnotator) e convertidos com `ffmpeg -i in.mp4 -vcodec libx264 -crf 23 -pix_fmt yuv420p out.mp4`.

**Modelo da tabela principal (tab03):** Detector | Rastreador | Config | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FP | FN | FPS do rastreador. As linhas são a escada sobre o detector ajustado (C1 e C2), mais BoT-SORT com o zero-shot, mais o oráculo.

---

## 8. Suposições não verificadas (consolidado)

1. A imagem atual do Kaggle tem Python ≥ 3.10 e aceita `rfdetr[train]==1.13.2` sem quebrar o torch e o CUDA. O caminho `/kaggle/input/...` do dataset não foi conferido.
2. `RFDETRMedium(resolution=768)` é aceito; o tempo de treino estimado (cerca de 15–40 min para 30 épocas e cerca de 1,3 mil imagens a 768 numa T4) é extrapolado do cookbook (50 épocas, cerca de 1.500 imagens a 512, 10–25 min) **[EST]**. O nome dos checkpoints por época e a forma do redimensionamento (quadrado ou com preservação de proporção) não foram conferidos.
3. A entrada do `predict` do rfdetr (RGB ou BGR), o id/nome "boat" no `COCO_CLASSES` e o suporte a FP16 não foram conferidos.
4. Os nomes de parâmetros e a convenção de `tracker_id = -1` para trilhas não confirmadas no `trackers` 2.7.1, a sintaxe exata do `trackers eval` e a igualdade de tratamento de distratores (classe 8) com o TrackEval não foram executados, só lidos em documentação e wheel.
5. O alinhamento temporal do GT em 0790_OB, 0799_OB e 1584, e o mapeamento entre a linha f do .mat e o quadro f−1 do OpenCV.
6. As câmeras Onshore são fixas (sem pan ou zoom); isso é verificável pela fig11.
7. O `.track()` da Ultralytics com RT-DETR (Plano B) funciona.
8. Treino no MPS (backward do `grid_sample`) e velocidade de inferência zero-shot no M1.
9. O professor aceita o RF-DETR (backbone DINOv2 ViT) como "ViT" para o tema. O argumento técnico é forte, mas convém dizer explicitamente.
10. Duração da apresentação e se o Grupo 3 adota o mesmo protocolo.
11. Referência bibliográfica completa do RF-DETR (Robinson et al., Roboflow, ICLR 2026): conferir antes de colocar no slide.

## 9. Referências principais

- Bewley et al. (SORT, ICIP 2016).
- Zhang et al. (ByteTrack, ECCV 2022).
- Aharon, Orfaig e Bobrovsky (BoT-SORT, arXiv:2206.14651).
- Dosovitskiy et al. (ViT, arXiv:2010.11929).
- Oquab et al. (DINOv2, arXiv:2304.07193).
- Carion et al. (DETR, ECCV 2020).
- Zhao et al. (RT-DETR, CVPR 2024).
- RF-DETR (Roboflow, github.com/roboflow/rf-detr).
- Prasad et al. (SMD, IEEE T-ITS 2017).
- Moosbauer et al. (benchmark SMD, CVPRW 2019).
- Kim et al. (SMD-Plus, JMSE 10(3):377, 2022).
- Luiten et al. (HOTA, IJCV 2021).
- Milan et al. (MOT16, arXiv:1603.00831).
- Ristani et al. (IDF1, ECCV-W 2016).
- Contexto apenas: Tang et al. (DMSORT, arXiv:2511.04128) e Han et al. (MAAT, JMSE 14(8):738).

---

**Arquivos citados:**
- Projeto: `/Users/juvenalbruno/Desktop/ViT/` (já contém `artigos/`, o PDF dos slides e `instructions.txt`).
- Protótipo do conversor: `/tmp/scratchpad/scripts/trackgt_to_mot.py`. Precisa ser adaptado para classe 1/8, recorte das caixas, regiões de ignorar e seqinfo.
- GT baixado (126 .mat): `/tmp/scratchpad/smdgt/`.
- Vídeos já baixados: `/tmp/scratchpad/smdvid/`.
- Divisão de teste conferida contra `/tmp/scratchpad/moos/vis_test.json`: são exatamente os 10 vídeos de teste listados.

O scratchpad é temporário. Copiar esses arquivos para o projeto ainda hoje.
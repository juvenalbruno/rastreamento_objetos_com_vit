# Metodologia do Grupo 4: rastreamento de embarcações com detector ViT no Singapore Maritime Dataset (SMD)

Este documento prioriza o rigor experimental. Usa duas marcações:
- **[VERIFICADO]**: conferido por nós nos arquivos .mat, no código ou na documentação.
- **[SUPOSIÇÃO Sx]**: depende de algo que ainda não verificamos. A lista completa está na seção 12.

Dois dados novos, apurados nesta etapa:
- O Mac já tem o Python 3.11.11 (`/opt/homebrew/bin/python3.11`) e o uv 0.12.15 instalados. Não é preciso instalar Python [VERIFICADO].
- As estatísticas por divisão da seção 1.5 foram calculadas agora sobre os 63 `*_TrackGT.mat` já baixados em `/tmp/scratchpad/smdgt/`. O protótipo do conversor está em `/tmp/scratchpad/scripts/trackgt_to_mot.py`. O scratchpad pode ser apagado, então copiem os dois para o projeto ainda hoje (etapa 0).

---

## 0. Decisões em uma página

| Item | Decisão | Papel das alternativas |
|---|---|---|
| Paradigma | Rastreamento por detecção: o ViT detecta e o rastreador dos artigos associa | Os três artigos são independentes do detector. "Implementar o ViT para rastreamento" = detector ViT + rastreador do artigo (+ ReID ViT opcional) |
| Rastreador principal | **BoT-SORT** (Aharon et al., 2022), com CMC e sem ReID | **SORT** é a linha de base mínima e **ByteTrack** o degrau intermediário; os três formam uma escada de ablação. OC-SORT entra só para cruzar com o Grupo 3 (opcional) |
| Detector ViT | **RF-DETR-S** (`rfdetr` 1.13.2, Apache-2.0): backbone **DINOv2 ViT-S** com atenção em janelas, decoder DETR, sem NMS. Ajuste fino no SMD com classe única | **Plano B:** RT-DETR-L da Ultralytics (híbrido: backbone CNN + transformer). **Plano C:** RF-DETR com pesos COCO, sem treino, só a classe `boat` |
| Onde entra o ViT | (1) Backbone do detector (obrigatório). (2) Embeddings de aparência DINOv2 ViT-S/14 no ReID do BoT-SORT (opcional) | — |
| Dados | SMD **VIS** (Onshore + Onboard) | NIR fica como trabalho futuro |
| Divisão | Por vídeo, seguindo Moosbauer et al. (2019) | O teste é usado uma única vez por configuração final |
| GT com identidade | `*_TrackGT.mat` (o índice do `Track` é o ID), convertido para MOTChallenge | Plano de contingência: ligar as caixas do ObjectGT por IoU (só para demonstração) |
| Classe | Agnóstica ("objeto marítimo"). A classe 9 (pássaro/avião) e as caixas do ObjectGT sem trilha viram **distratores** | — |
| Métricas | **HOTA** (com DetA, AssA, LocA) como principal; depois IDF1, MOTA, IDSW, FP, FN e FPS. Na detecção: AP50, AP50:95, APsmall | — |
| Ferramentas | roboflow `trackers` 2.7.1 para os rastreadores e a avaliação. TrackEval (fork `trackeval` 1.3.0) para conferir os números | Ultralytics `.track()` só em demonstração, nunca na tabela |

---

## 1. Decisões e justificativas

### 1.1 Perguntas de pesquisa e hipóteses
As hipóteses devem ser registradas no repositório (`docs/hipoteses.md`) antes de olhar o teste.

- **QP1 (contribuição do ViT):** com o rastreador e a configuração fixos, um detector com backbone ViT (RF-DETR/DINOv2) melhora o rastreamento em relação a um detector CNN (YOLO)?
  - **H1:** ΔHOTA > 0, concentrado em **DetA**. O AssA deve variar pouco.
- **QP2 (contribuição de cada componente dos artigos):** com o detector ViT fixo, quanto cada degrau acrescenta? Os degraus são SORT → ByteTrack (associação de score baixo + buffer) → BoT-SORT sem CMC (Kalman xywh) → BoT-SORT completo (CMC).
  - **H2:** ByteTrack ≥ SORT em HOTA e IDF1, porque o SORT com max_age=1 quebra a identidade a cada falha do detector.
  - **H3:** o efeito do CMC é ≈ 0 no Onshore (controle negativo) e talvez positivo no Onboard, com amostra pequena. O DMSORT, no próprio SMD, encontrou efeito quase nulo da compensação afim.
- **QP3 (onde está o gargalo):** detecção ou associação?
  - **H4:** com detecções perfeitas (oráculo = GT), o HOTA sobe muito. Logo, o gargalo é a detecção.
  - Indício a favor: nos vídeos de teste Onshore a maioria das trilhas dura o vídeo inteiro. Por exemplo, MVI_1484 tem 3 trilhas e 1.800 caixas em 600 quadros, e MVI_1627 tem 7 trilhas e 4.200 caixas [VERIFICADO]. A associação tende a ser fácil e as diferenças entre rastreadores tendem a ser pequenas.
- **QP4 (opcional):** embeddings ViT na associação (ReID) melhoram IDF1 e AssA?

### 1.2 Rastreador principal: BoT-SORT; papel do SORT e do ByteTrack
- **Por que BoT-SORT:**
  - É o mais completo dos três artigos e herda o BYTE, que recupera navios distantes ou ocluídos a partir de detecções de score baixo.
  - O Kalman com estado (x, y, w, h) se ajusta melhor a cascos longos.
  - É o único com compensação de movimento de câmera (CMC), relevante no Onboard.
  - Aceita ReID plugável, o segundo ponto de entrada do ViT.
- **Papel dos outros dois:** não são concorrentes descartados, são os degraus da ablação (E2). Isso permite atribuir o ganho a cada ideia de cada artigo.
- **Ressalva a declarar na apresentação:** no SMD, o DMSORT mediu ByteTrack e BoT-SORT praticamente empatados (HOTA 72,15 contra 72,13). As câmeras Onshore são fixas [SUPOSIÇÃO S1], o que torna o CMC irrelevante ali. Não prometer ganho do BoT-SORT.
- **Escolha de implementação:** os três rastreadores (e o OC-SORT) vêm do mesmo pacote, `trackers` 2.7.1. Assim a única diferença entre eles é o algoritmo, não a implementação.

### 1.3 Detector ViT
- **Principal: RF-DETR-S em 640 px** (múltiplo de 32, exigido pelo patch 16 × 2 janelas).
  - O backbone é um ViT de fato (DINOv2), sem encoder CNN. Isso permite contar com clareza a história do professor: CNN (YOLO, Grupo 3) contra ViT.
  - O treino cabe em poucas linhas, aceita formato YOLO ou COCO, sai direto em `sv.Detections`, tem licença Apache-2.0 e traz a classe `boat` nos pesos COCO.
- **Plano B: RT-DETR-L da Ultralytics** (`RTDETR('rtdetr-l.pt').train(...)`, formato YOLO). Na apresentação, deixar explícito que é híbrido: backbone CNN HGNetv2 + encoder/decoder transformer.
- **Plano C (garantido no dia 1):** RF-DETR com pesos COCO, sem treino, filtrando `boat`.
- **Evitar no prazo:** DETR e Deformable DETR (convergência lenta), YOLOS e ViTDet (código antigo, Detectron2) e DEIMv2 (licença não comercial e treino por repositório).

### 1.4 Onde o ViT entra na pipeline
1. **Detector:** o DINOv2 ViT-S extrai features globais por autoatenção, que viram caixas sem NMS. É a contribuição central, medida em E1 e E4.
2. **Associação (opcional, E8):** um encoder `timm/vit_small_patch14_dinov2.lvd142m` (Apache-2.0) implementa `extract_embeddings(detections, frame) -> (N, 384)` e é passado como `reid_model` do `BoTSORTTracker`.
3. **O Kalman, a atribuição húngara/LAPJV, o BYTE e o CMC continuam clássicos.** Dizer isso explicitamente evita vender um "rastreador ViT" que não existe nos artigos.

### 1.5 Subconjunto e divisão (por vídeo, Moosbauer et al., 2019)
Estatísticas calculadas agora sobre o TrackGT [VERIFICADO]:

| Conjunto | Vídeos | Quadros (TrackGT) | Trilhas | Caixas | Uso |
|---|---|---|---|---|---|
| Treino | 25 Onshore (1451_Haze, 1452_Haze, 1478, 1479, 1481, 1482, 1583, 1584*, 1587, 1592, 1609, 1610, 1613, 1614, 1615, 1617, 1619, 1620, 1622, 1623, 1624, 1625, 1644, 1645, 1646) + MVI_0801_OB | 12.409 | 229 | 98.669 | Ajuste fino do detector, com 1 a cada 10 quadros (≈1,2 mil imagens) |
| Validação | MVI_1469, MVI_1578, MVI_0790_OB | 1.705 | 20 | 8.997 | Parada antecipada do detector; ajuste de limiares e parâmetros dos rastreadores |
| **Teste (principal)** | MVI_1448_Haze, 1474, 1484, 1486, 1582, 1612, 1626, 1627, 1640 + MVI_0797_OB | 5.112 | 88 | 40.556 (444 da classe 9) | Relato final |
| Teste-limpo (sensibilidade) | Teste sem 0797_OB e 1484 | 3.912 | 83 | 37.989 | Análise de sensibilidade |
| Onboard extra | MVI_0799_OB (fora do treino e do ajuste) | 600 | 5 | 560 | Só no estudo do CMC (E5) |

\* MVI_1584 tem mais quadros no ObjectGT (550) que no vídeo (539). Só entra no treino se a sobreposição visual confirmar o alinhamento; caso contrário, sai.

- **Por que dividir por vídeo:** quadros vizinhos são quase idênticos. Sortear quadros entre treino e teste infla os resultados; é o que ocorre no DMSORT (divisão 60/20/20 por quadro) e no MAAT (mAP50 de 0,988).
- **MVI_0799_OB:** pela nossa leitura das Tabelas 2 e 3 de Moosbauer, ele não entra no split [SUPOSIÇÃO S2]. Nós o reservamos como sequência Onboard extra.
- **Poder estatístico do Onboard:** as 4 sequências Onboard têm de 2 a 5 trilhas e no máximo 1 ou 2 objetos simultâneos [VERIFICADO]. Qualquer conclusão sobre CMC no Onboard é apenas indicativa.
- **Fora do experimento:** NIR (sem validação no split de referência e sem tempo).

### 1.6 IDs de trilha para a avaliação MOT
O SMD **tem** GT com identidade: o `*_TrackGT.mat` dos 63 vídeos anotados (534 trilhas), confirmado por Moosbauer et al. e pelo PDF "Explanation of GT files" [VERIFICADO]. A ordem das linhas do ObjectGT **não** serve como ID: muda entre quadros em cerca de 31% dos casos. Regras do conversor (`scripts/02_trackgt_to_mot.py`, partindo do protótipo):

1. `Track = loadmat(...)["Track"][0]`. O elemento `o` (contado a partir de 0) recebe `id = o + 1`.
2. A linha `f` (a partir de 0) de `Track(o).BB` vira `frame = f + 1` e corresponde ao quadro `f` lido pelo OpenCV. **Conferir por sobreposição visual.**
3. Descartar linhas todas iguais a 0 (antes de o objeto aparecer), todas iguais a -1 (depois que ele some) ou com NaN.
4. Recortar as caixas a 1920×1080. Descartar caixas com w < 2 ou h < 2 depois do recorte (3,2% das caixas saem da imagem).
5. A classe da trilha é a **moda** de `Track(o).Object` ao longo da vida. Se a moda for 9 (pássaro/avião), a trilha inteira vira distrator (classe 8). Caso contrário, classe 1. Como 7,5% das trilhas trocam de classe, a regra evita quebrar identidades no GT.
6. Caixas do ObjectGT sem par no TrackGT (IoU < 0,5 com todas as caixas de trilha do mesmo quadro) viram linhas de **distrator (classe 8)**, com ID único ≥ 100000. Elas funcionam como região "não penalizar" e tratam o problema dos 39% de caixas sem trilha em 0797_OB e dos 25% em 1484.
7. `gt.txt`: `frame,id,x,y,w,h,1,classe,1`.
8. `seqinfo.ini`: `seqLength` = número de linhas do TrackGT (máximo de 600), conferido como ≤ número de quadros do vídeo (`cv2.CAP_PROP_FRAME_COUNT` e contagem real). `frameRate=30`, `imWidth=1920`, `imHeight=1080`.
9. Os rastreadores só rodam nos quadros 1..seqLength. Quadros fora desse intervalo geram o erro "invalid timesteps" no TrackEval.
10. Seqmaps em `data/mot/seqmaps/SMD-{val,test,testclean,onboard}.txt`, com cabeçalho `name`.

Os distratores funcionam porque:
- No TrackEval com `DO_PREPROC=True`, só a classe 1 é pontuada. Detecções do rastreador casadas (IoU ≥ 0,5) com GT das classes 2, 7, 8 ou 12 são removidas e não contam como FP.
- O `trackers eval` com `class_config='mot17'` (padrão) faz o mesmo: pontua só a classe 1 e trata 2, 7, 8 e 12 como distratores [VERIFICADO por leitura de código; o comportamento em execução é testado no E0].
- **Protocolo "sem distratores"** (sensibilidade): basta omitir as linhas da classe 8.

**Plano de contingência para um vídeo sem TrackGT utilizável** (não é o caso do teste):
- Ligar as caixas do ObjectGT entre quadros consecutivos por atribuição húngara com IoU ≥ 0,5. Em 94% dos pares consecutivos a caixa é idêntica, então a ligação é quase trivial.
- Revisar visualmente.
- Declarar que esse GT foi gerado por algoritmo baseado em IoU, o que favorece rastreadores por IoU. Usar só em demonstração, nunca na tabela principal.

### 1.7 Classes
- **Rastreamento de classe única**, como em Moosbauer.
- Classes positivas: {1 Ferry, 2 Buoy, 3 Vessel, 4 Speed boat, 5 Boat, 6 Kayak, 7 Sail boat, 10 Other}.
- A classe 9 vira distrator. A classe 8 (pessoa nadando) não tem nenhuma caixa no TrackGT [VERIFICADO].
- No **treino do detector**, as caixas da classe 9 são omitidas (contam como fundo). Também são omitidas as entradas com `Object == 0` (erro conhecido em MVI_1613).

---

## 2. Arquitetura da pipeline

```
Vídeo .avi (MJPEG, 1920x1080, 30 fps)            [30 fps verificado em 6 de 81 vídeos; conferir todos]
   |  decodificação quadro a quadro com OpenCV (sem extrair JPGs: o M1 tem 8 GB)
   v
[1] DETECTOR ViT: RF-DETR-S @640
    backbone DINOv2 ViT-S (atenção em janelas) -> projetor multiescala -> decoder DETR deformável
    (300 queries, casamento húngaro 1-para-1, SEM NMS) -> caixas xyxy + score, classe única
   |  score >= 0,05
   v
[2] CACHE DE DETECÇÕES   outputs/dets/<detector>/<seq>.txt   (formato MOT det: f,-1,x,y,w,h,score,-1,-1,-1)
    <- ponto de congelamento: todos os rastreadores leem o MESMO arquivo
   |
   +--> SORT       (Kalman 7D u,v,s,r + Hungarian/IoU; só det >= tau_alto)
   +--> ByteTrack  (Kalman 8D x,y,a,h + BYTE: 1º estágio alto, 2º estágio 0,1<s<tau_alto)
   +--> BoT-SORT   (Kalman 8D x,y,w,h + BYTE + CMC por fluxo óptico esparso/RANSAC [+ ReID DINOv2, opcional])
   |        ^ o quadro BGR é passado só para o CMC e o ReID
   v
[3] TRILHAS  outputs/tracks/<detector>/<rastreador>_<config>/<seq>.txt   (f,id,x,y,w,h,1,-1,-1,-1)
   |
   +--> [4] AVALIAÇÃO   trackers eval (principal) e TrackEval (conferência)  <- GT MOT (TrackGT convertido)
   |        HOTA/DetA/AssA/LocA, IDF1, MOTA, IDSW, FP, FN, MT/ML, Frag  ->  outputs/eval/*.json|csv
   +--> [5] VISUALIZAÇÃO  vídeo com caixas, IDs e rastro  ->  outputs/videos/*.mp4
```

Divisão de tarefas entre as máquinas:
- **GPU (Kaggle T4):** passos 1 e 2.
- **CPU (Mac M1 ou Kaggle):** passos 3 a 5. O rastreamento sobre o cache leva segundos ou minutos.

---

## 3. Protocolo de comparação justa (regras que não se quebram)

| # | Regra | Como garantir |
|---|---|---|
| R1 | **Detector fixo entre rastreadores** | Cada detector roda uma vez por vídeo, com cache em score ≥ 0,05. O piso de 0,1 do BYTE é aplicado explicitamente: o `ByteTrackTracker` do `trackers` não tem piso, o `BoTSORTTracker` tem piso fixo de 0,1. O SORT recebe só detecções ≥ τ_alto, porque não tem 2º estágio (mesmo protocolo do artigo do ByteTrack) |
| R2 | **Mesma implementação** | Todos os rastreadores vêm do `trackers` 2.7.1. Não misturar o Ultralytics `.track()` na tabela: ele não tem SORT, usa limiares padrão de 0,25 e não escala o buffer por fps |
| R3 | **Parâmetros explícitos, em duas configurações** | **P** = valores dos artigos, definidos à mão (os padrões da biblioteca são diferentes; por exemplo, o buffer do SORT é 30 e não max_age=1). **T** = ajustada na validação, com **o mesmo orçamento** (mesma grade) para cada rastreador e para cada detector |
| R4 | **Teste usado uma única vez** | Limiar, época, resolução e parâmetros saem da validação. O teste é avaliado só nas configurações finais e o log registra cada execução nele |
| R5 | **Mesmo GT, seqmap, avaliador e versão para todos, inclusive o Grupo 3** | Kit de avaliação compartilhado: conversor + `data/mot/` + `scripts/30_eval.py` + `configs/trackers_P.yaml` |
| R6 | **YOLO × ViT em igualdade** | Mesmos vídeos e as **mesmas imagens** de treino (o mesmo dataset em formato YOLO serve ao RF-DETR, ao YOLO e ao RT-DETR), mesma resolução nominal (640), mesmo número de épocas, parada antecipada na mesma validação, classe única nos dois. Limiar: P fixo e T ajustado por detector com orçamento igual. Reportar parâmetros e latência medidos de cada um (a capacidade do modelo é um fator de confusão) |
| R7 | **Relato por vídeo e agregado** | Tabela COMBINED + por vídeo. Para as diferenças principais: ΔHOTA pareado por vídeo com IC de 95% por bootstrap (10.000 reamostragens dos 10 vídeos). Se o IC inclui 0, escrever "sem evidência de diferença" |
| R8 | **Rastreabilidade** | Salvar com cada resultado `pip freeze`, hash do commit, YAML da configuração e sementes (`cv2.setRNGSeed(0)` para o RANSAC do CMC; semente do treino). Nome da execução: `<detector>__<rastreador>_<config>__<split>` |

**Configuração P** (valores dos artigos). Os nomes dos parâmetros são os do `trackers` [SUPOSIÇÃO S3: confirmar com `inspect.signature`]:

| | SORT | ByteTrack | BoT-SORT |
|---|---|---|---|
| Estado do Kalman | 7D (u, v, s, r) | 8D (x, y, a, h) | 8D (x, y, w, h) |
| Score de entrada | ≥ 0,6 (filtrado no cache) | alto 0,6 (`high_conf_det_threshold`); baixo 0,1 (filtrado) | alto 0,6; baixo 0,1 |
| Nova trilha | 3 associações seguidas (`minimum_consecutive_frames=3`) | score ≥ 0,7 (`track_activation_threshold`) + confirmação no quadro seguinte (=2) | score ≥ 0,7, =2 |
| IoU mínimo | 0,3 | ≈0,2 no 1º estágio (match 0,8), 0,5 no 2º | 0,2 / 0,5 / 0,3 (não confirmadas) |
| Tolerância sem detecção | 1 quadro (`lost_track_buffer=1`) | 30 quadros | 30 quadros |
| `frame_rate` | 30 | 30 | 30 |
| CMC | — | — | `sparseOptFlow`, `cmc_downscale=2` |
| ReID | — | — | desligado (ligado só no E8) |

**Configuração T:** grade de 45 combinações por rastreador, otimizando o HOTA COMBINED na validação.
- ByteTrack e BoT-SORT: τ_alto ∈ {0,3; 0,4; 0,5; 0,6; 0,7}, nova trilha = τ_alto + 0,1, buffer ∈ {30, 60, 90}, IoU mínimo do 1º estágio ∈ {0,1; 0,2; 0,3}.
- SORT: τ ∈ {0,3…0,7} × max_age ∈ {1, 5, 30} × IoU ∈ {0,1; 0,2; 0,3}.
- A calibração por detector importa: os scores de um DETR têm distribuição diferente dos de um YOLO e dos limiares 0,6/0,7, que foram calibrados para YOLOX.

---

## 4. Experimentos e ablações

| ID | Pergunta | O que varia | O que fica fixo | Saída | Prioridade |
|---|---|---|---|---|---|
| **E0** | O GT e o avaliador estão corretos? | — | — | 5 testes unitários (abaixo) | Obrigatório |
| **E1** | Qualidade do detector ViT | RF-DETR COCO sem treino × com ajuste fino | Teste e GT | AP50, AP50:95, APsmall, P/R/F1 em τ_alto, F-máx com IoU 0,5 e 0,3 | Obrigatório |
| **E2** | Contribuição de cada artigo | SORT → ByteTrack → BoT-SORT sem CMC → BoT-SORT | RF-DETR com ajuste fino, configuração P (e depois T) | HOTA, DetA, AssA, IDF1, MOTA, IDSW, Frag | Obrigatório |
| **E3** | Teto da associação e gargalo | Detecções = GT da classe 1 com score 1,0 (oráculo) | Os 3 rastreadores, configuração P | HOTA do oráculo; "gap de detecção" = HOTA_oráculo − HOTA_ViT | Obrigatório (barato) |
| **E4** | CNN × ViT (isola o detector) | Detector: YOLO × RF-DETR (os dois com ajuste fino) | Rastreador e configuração, rodando os 3 rastreadores | ΔHOTA, ΔDetA, ΔAssA, IC bootstrap, fração do gap fechada = (H_ViT − H_YOLO)/(H_oráculo − H_YOLO) | Obrigatório (ao menos o 4a) |
| **E5** | O CMC ajuda? | `enable_cmc` ligado/desligado (e `sparseOptFlow` × `ecc`, se houver tempo) | Detector, BoT-SORT P | Onboard {0797, 0799}; Onshore como **controle negativo** (esperado Δ≈0; se piorar, o CMC está introduzindo ruído das ondas) | Obrigatório (barato) |
| **E6** | Sensibilidade | Curva de τ_alto (0,1 a 0,8); IoU 0,3 em CLEAR/Identity; teste-limpo; protocolo sem distratores | — | Curvas e tabela de robustez | τ e IoU 0,3: obrigatórios; resto desejável |
| **E7** | Quanto vale o ajuste? | Configuração P × T | Detector | Ganho no teste (com a ressalva de que a validação tem só 20 trilhas) | Obrigatório |
| **E8** | ViT na associação | ReID: nenhum × DINOv2 ViT-S/14 (× OSNet, CNN treinada em pessoas) | RF-DETR, BoT-SORT | IDF1, AssA, IDSW | Opcional |
| **E9** | Decompor o "efeito ViT" | RT-DETR-L (backbone CNN + transformer, sem NMS) entre YOLO e RF-DETR | Mesmos dados e treino | Escada CNN → híbrido → ViT | Opcional |

**E0: testes do avaliador** (critério de pronto: todos passam).
1. GT avaliado contra ele mesmo (predição = linhas da classe 1): HOTA = MOTA = IDF1 = 100.
2. GT com IDs trocados no meio de uma trilha: IDSW = 1 e IDF1 < 100.
3. Predição só com as caixas de distrator: FP = 0.
4. `trackers eval` e TrackEval (`trackeval==1.3.0`, `DO_PREPROC=True`) em 2 sequências: números iguais até a 2ª casa decimal.
5. Sobreposição visual do GT em 3 quadros de cada vídeo de val e teste: alinhamento temporal confirmado.

**E4, em ordem de prioridade:**
- **(4a)** YOLO COCO × RF-DETR COCO, os dois sem treino, filtrando `boat`. É perfeitamente justo e custa cerca de 30 min.
- **(4b)** det.txt do Grupo 3, **somente se** o detector deles não tiver visto os vídeos de teste. Pedir a eles a lista de vídeos de treino. Trocar det.txt, não tabelas: rodamos nossos rastreadores sobre as detecções deles.
- **(4c)** YOLO próprio (YOLO11s ou a mesma versão do Grupo 3), com `single_cls=True`, `imgsz=640` e o mesmo dataset e número de épocas.

**Ressalva honesta para o E4:** trocar YOLO por RF-DETR muda ao mesmo tempo o backbone, o pré-treino (DINOv2 em LVD-142M), o decoder, a perda e a presença ou ausência de NMS. Medimos o efeito da **família de detectores**, não do backbone isolado. A comparação RT-DETR × RF-DETR (E9), ambos DETR sem NMS, é a aproximação mais limpa possível no prazo.

---

## 5. Métricas e medição de FPS

**Rastreamento** (IoU de 0,5 para CLEAR e Identity; o HOTA integra α de 0,05 a 0,95):

| Métrica | O que mede |
|---|---|
| **HOTA** (principal) | √(DetA·AssA), equilibra detecção e associação (recomendada pelo TrackEval) |
| **DetA / AssA** | Separa o efeito do detector (esperado em E4) do efeito do rastreador (esperado em E2) |
| LocA | Precisão de localização. Fica limitada pelas caixas frouxas e "em degraus" do GT |
| IDF1, IDSW, Frag | Preservação de identidade |
| MOTA, FP, FN, MT, ML | Comparabilidade com o Grupo 3 e com a literatura |

**Detecção:**
- Calculada com `pycocotools` a partir do cache, sobre **todos** os 5.112 quadros de teste.
- O JSON COCO de teste é gerado do mesmo `gt.txt`: classe 1 vira anotação normal e classe 8 vira `iscrowd=1` (região ignorada). É o mesmo GT do rastreamento.
- Métricas: AP50, AP50:95, APsmall (área < 32² na resolução original; 13,6% das caixas estão nessa faixa) e P/R/F1 no limiar operacional.
- F-máx com IoU 0,5 e 0,3, só como contexto em relação ao 0,875 de Moosbauer (não diretamente comparável).

**FPS** (sempre declarar GPU/CPU, resolução, FP32 ou FP16 e batch 1):
1. **Só o detector** (T4 do Kaggle):
   - 500 quadros de um vídeo de teste pré-carregados na memória, sem contar a decodificação;
   - 20 iterações de aquecimento;
   - `torch.cuda.synchronize()` antes de cada leitura do relógio (`torch.mps.synchronize()` no M1);
   - reportar média, p50 e p95 em ms e FPS = 1000/média;
   - YOLO e RF-DETR **na mesma GPU, mesma resolução e mesma precisão**.
2. **Só o rastreador** (CPU, uma thread, `OMP_NUM_THREADS=1`): tempo de `update()` por quadro sobre o cache. No BoT-SORT o CMC entra na conta; a decodificação não.
3. **Pipeline completa:** tempo de relógio de um vídeo inteiro, da decodificação à escrita das trilhas.
4. Não comparar com o FPS de artigos (outro hardware, TensorRT). Os números de latência do RF-DETR na T4 são com TensorRT FP16; os nossos serão em PyTorch.

---

## 6. Etapas de desenvolvimento (entregável e critério de pronto)

| # | Etapa | Entregável | Pronto quando |
|---|---|---|---|
| 0 | Preservar o GT e alinhar com o Grupo 3 | `data/raw/smd_gt/` (126 .mat); mensagem ao Grupo 3 com a proposta de protocolo (split, GT, classe única, avaliador, configuração P, det.txt) | .mat copiados; mensagem enviada |
| 1 | Ambiente | `.venv` local (Python 3.11) + notebook Kaggle com T4 e dataset anexado; `scripts/00_check_env.py` | Imprime versões; `import trackers, rfdetr` funciona no Kaggle; `torch.cuda.is_available()` = True |
| 2 | Conversão do GT e divisões | `data/mot/SMD-{val,test,testclean,onboard}/<seq>/{gt/gt.txt,seqinfo.ini}`, seqmaps, `data/det/smd_yolo/` (+ COCO), `outputs/stats/gt_stats.csv` | Teste = 10 vídeos, 5.112 quadros, 88 IDs, 40.556 caixas de trilha; **E0 passa** |
| 3 | Linha de base sem treino (plano C) | `outputs/dets/rfdetr_s_coco/*.txt` (val, teste, 0799) + AP | Cache completo; AP calculado |
| 4 | Rastreamento P + oráculo | `outputs/tracks/...`, `outputs/eval/*_P_*.json` para SORT, ByteTrack, BoT-SORT (±CMC) e oráculo | Tabela completa no teste com o detector sem treino. **É o "resultado mínimo garantido"** |
| 5 | Ajuste fino do RF-DETR-S (Kaggle) | `checkpoint_best_total.pth` + log de treino | Teste de 1 época cronometrado; treino terminado ou checkpoint parcial salvo; AP de validação > sem treino |
| 6 | Inferência do detector ajustado | `outputs/dets/rfdetr_s_ft/*.txt`, AP no teste (E1) | Cache completo; tabela E1 |
| 7 | Ajuste na validação e teste final | `configs/trackers_T_<detector>.yaml`, E2 (P e T) e E7 | Grade de 45 configurações por rastreador; teste avaliado uma vez |
| 8 | YOLO × ViT | E4a (+ 4b ou 4c) | Tabela com ΔHOTA/DetA/AssA e IC bootstrap |
| 9 | Ablações | E5, E6 (+ E8 e E9 se houver tempo) | Gráficos gerados por script |
| 10 | FPS | `outputs/fps/fps.csv` | Três medições com hardware declarado |
| 11 | Congelamento | Figuras, 2 vídeos qualitativos (1 Onshore, 1 Onboard), `README.md` de reprodução, tabelas finais | Nenhum número no slide sem arquivo de origem em `outputs/` |

---

## 7. Cronograma (14/12 à noite até 17/12 de manhã)

| Quando | Obrigatório | Opcional | Ponto de decisão |
|---|---|---|---|
| **14/12, noite (≤ 2 h)** | Etapa 0; etapa 1 (venv local; notebook Kaggle com "GPU T4 x2", usando 1 GPU, e dataset anexado); iniciar etapa 2 (conversor de val e teste) | Baixar para o Mac os 14 vídeos de val, teste e 0799 (para o CMC local e a visualização) | — |
| **15/12, manhã** | Terminar a etapa 2 e o **E0**; gerar o dataset de treino (1/10) **no Kaggle** | — | E0 precisa passar antes de qualquer resultado |
| **15/12, tarde** | Etapa 3 (RF-DETR COCO na GPU); etapa 4 (E2-P e E3 com o detector sem treino) → **resultado mínimo garantido**. Em paralelo: teste de 1 época e **lançar o ajuste fino até as 17h** | E4a (YOLO COCO sem treino) | **17h:** se o RF-DETR não treinar (erro, memória, versão do torch), passar imediatamente ao plano B (RT-DETR-L da Ultralytics) |
| **15/12, noite** | Ajuste fino rodando; script de grade (etapa 7) pronto e testado no detector sem treino | Treinar o YOLO próprio (E4c) na mesma sessão, depois do RF-DETR | — |
| **16/12, manhã** | Etapa 6 (inferência + E1); etapa 7 (configuração T na validação, avaliação única no teste) | — | **12h:** sem checkpoint final, usar o melhor checkpoint parcial (EMA) ou ficar com o detector sem treino e reportar assim |
| **16/12, tarde** | Etapa 8 (E4); E5 (CMC); E6 (τ e IoU 0,3); etapa 10 (FPS) | E6 teste-limpo e sem distratores; E8 (ReID DINOv2); E9 (RT-DETR) | — |
| **16/12, noite** | Etapa 11; **congelar os resultados às 22h**; montar os slides de resultados | Bootstrap e gráficos por vídeo | Depois das 22h, nenhum experimento novo |
| **17/12, manhã** | Revisar os slides, ensaiar, levar os vídeos qualitativos em arquivo local | — | — |

---

## 8. Ambiente e estrutura do repositório

**Mac (desenvolvimento, rastreamento, avaliação e figuras):**
```bash
cd /Users/juvenalbruno/Desktop/ViT
mkdir -p data/raw && cp -R /tmp/scratchpad/smdgt data/raw/smd_gt
mkdir -p scripts && cp /tmp/scratchpad/scripts/trackgt_to_mot.py scripts/02_trackgt_to_mot.py
uv venv -p /opt/homebrew/bin/python3.11 .venv && source .venv/bin/activate
uv pip install "trackers==2.7.1" "supervision==0.33.4" "trackeval==1.3.0" opencv-python scipy pandas matplotlib pycocotools
```
- O M1 não treina: 8 GB de RAM, e o backward do grid_sample em MPS é incerto [SUPOSIÇÃO S4].
- Decodificar os vídeos sob demanda, sem extrair JPGs.

**Kaggle (detector: treino, inferência e FPS):**
- "GPU T4 x2"; **não usar a P100**, porque o torch 2.15 não tem wheels para Pascal.
- Anexar o dataset `mmichelli/singapore-maritime-dataset`. O caminho é `/kaggle/input/...` [SUPOSIÇÃO S5: conferir com `!ls`].
```python
!python --version; python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
!pip install -q "rfdetr[train]==1.13.2" "trackers==2.7.1" pycocotools
# conferir de novo torch.__version__ e cuda; se o pip trocou o torch, reiniciar o kernel
from rfdetr import RFDETRSmall
model = RFDETRSmall(resolution=640)                       # [SUPOSIÇÃO S6: nome do argumento]
model.train(dataset_dir="/kaggle/working/smd_det", epochs=40, batch_size=8,
            grad_accum_steps=2, lr=1e-4, output_dir="/kaggle/working/rfdetr_s_smd")
# inferência:
model = RFDETRSmall(pretrain_weights="/kaggle/working/rfdetr_s_smd/checkpoint_best_total.pth")
det = model.predict(frame_rgb, threshold=0.05)            # retorna sv.Detections
```
- Estimativa de tempo: 20 a 60 min para cerca de 1,2 mil imagens em 640. É uma extrapolação do cookbook (10 a 25 min para 50 épocas com cerca de 1,5 mil imagens em 512) [SUPOSIÇÃO S7]. O teste de 1 época decide.
- Plano B:
```python
from ultralytics import RTDETR
RTDETR("rtdetr-l.pt").train(data="smd.yaml", epochs=40, imgsz=640, batch=8, single_cls=True)
```

**Núcleo do rastreamento** (`scripts/20_track.py`):
```python
tracker = BoTSORTTracker(frame_rate=30, lost_track_buffer=30, track_activation_threshold=0.7,
                         high_conf_det_threshold=0.6, enable_cmc=True, cmc_method="sparseOptFlow")
for f in range(1, seq_len + 1):
    ok, frame = cap.read()
    det = sv.Detections(xyxy=xyxy[f], confidence=score[f], class_id=np.zeros(n[f], int))
    out = tracker.update(det, frame=frame)        # o frame só é usado no CMC e no ReID
    # gravar f, tracker_id, x, y, w, h, 1, -1, -1, -1, descartando tracker_id < 0 [SUPOSIÇÃO S3]
```

**Avaliação** (`scripts/30_eval.py`):
```bash
trackers eval --gt_dir data/mot/SMD-test --predictions_dir outputs/tracks/rfdetr_s_ft/botsort_P \
  --seqmap data/mot/seqmaps/SMD-test.txt --metrics CLEAR HOTA Identity --threshold 0.5 \
  --output outputs/eval/rfdetr_s_ft__botsort_P__test.json      # [S3: confirmar a sintaxe com --help]
```
Para conferir, usar a API do TrackEval: `trackeval.Evaluator` + `trackeval.datasets.MotChallenge2DBox`, com `BENCHMARK='SMD'`, `SPLIT_TO_EVAL='test'`, `DO_PREPROC=True`, `SEQMAP_FILE=...` e as métricas `HOTA()`, `CLEAR()` e `Identity()`.

**Estrutura do repositório** (`/Users/juvenalbruno/Desktop/ViT/`):
```
artigos/                    # PDFs (já existe)
docs/hipoteses.md           # H1-H4 registradas antes do teste
configs/split_moosbauer.yaml  trackers_P.yaml  trackers_T_<det>.yaml  rfdetr_s.yaml
scripts/00_check_env.py  01_get_gt.py  02_trackgt_to_mot.py  03_build_det_dataset.py
        04_sanity_checks.py (E0 + sobreposições)  10_detect.py  20_track.py  21_oracle.py
        30_eval.py  31_bootstrap.py  40_bench_fps.py  50_render_video.py
notebooks/kaggle_rfdetr.ipynb
data/            (no .gitignore)  raw/smd_gt  mot/  det/smd_yolo  det/smd_coco
outputs/         dets/  tracks/  eval/  fps/  figures/  videos/  runs.log
README.md        # como reproduzir cada tabela
```

---

## 9. Limitações do GT e ameaças à validade (para relatar com honestidade)

| Problema [VERIFICADO na análise dos .mat] | Efeito | Tratamento |
|---|---|---|
| TrackGT tem no máximo 600 quadros (11 vídeos têm ObjectGT mais longo) | Quadros depois do 600 ficam sem ID | Avaliar só em 1..seqLength; depois disso, só demonstração qualitativa |
| Caixas do ObjectGT sem trilha: 3,2% no total; 39% em 0797_OB, 25% em 1484 (ambos no teste) | Detecções corretas contariam como FP | Distratores (classe 8) + análise com teste-limpo |
| 49 saltos suspeitos de ID: 1545_NIR, 1469 (validação), 1640 (teste) | IDSW "do GT" | Igual para todos os métodos (comparação pareada); mostrar o resultado por vídeo com nota |
| 7,5% das trilhas trocam de classe | Avaliação por classe fica instável | Classe única; classe da trilha pela moda |
| Caixas frouxas e "em degraus" (94% dos pares consecutivos idênticos; Moosbauer usou IoU 0,3) | LocA e MOTA baixos para todos | HOTA como métrica principal + sensibilidade com IoU 0,3 |
| ObjectGT maior que o vídeo em 0790_OB, 0799_OB e 1584 | Possível desalinhamento temporal | Sobreposição visual; 1584 fora do treino se não confirmar |
| Onboard: 4 vídeos, 13 trilhas, 1 ou 2 objetos simultâneos | CMC sem poder estatístico | Tratar como estudo de caso indicativo |
| Teste: 10 vídeos, 88 trilhas | Diferenças pequenas não são significativas | IC por bootstrap; não interpretar diferenças de poucos IDSW |

**Ameaças à validade:**
- **Interna:** uma única semente de treino (não há como estimar a variância do ajuste fino); a validação tem 20 trilhas, com risco de sobreajuste da configuração T (por isso a P também é reportada).
- **De construto:** classe única; o SMD-Plus corrige as caixas mas não tem IDs, então o MOT precisa usar o TrackGT original.
- **Externa:** só VIS, com predominância Onshore e muitos navios parados.
- **Comparabilidade com a literatura:** DMSORT (HOTA ≈72) e MAAT (≈43) usam outros protocolos e GT. São contexto, não comparação.

---

## 10. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| **O ajuste fino não termina a tempo** | (1) O resultado mínimo garantido já existe no dia 15 (RF-DETR sem treino + 3 rastreadores + oráculo). (2) Usar o melhor checkpoint parcial (EMA e best são salvos por padrão). (3) Reduzir para 20 épocas, 1/20 dos quadros ou 512 px. (4) Plano B: RT-DETR-L. A apresentação muda de "efeito do ajuste fino" para "detector ViT sem treino × com treino parcial", e os experimentos E2, E3 e E5 continuam válidos |
| `pip` troca o torch no Kaggle ou a cota de GPU acaba | Conferir a versão e o CUDA depois de instalar; fixar as versões; Colab T4 como alternativa; o consumo total estimado é inferior a 6 h de GPU |
| A API do `trackers` é diferente da pesquisada | Testar `inspect.signature` na etapa 1. Alternativa: `sort.py` oficial (GPL) + ByteTrack/BoT-SORT da Ultralytics alimentados pelo cache, declarando que as implementações diferem |
| Avaliador errado (classe 1, `np.int`, seqLength) | E0 obrigatório; fork `trackeval` 1.3.0 já corrigido para NumPy 2 |
| O Grupo 3 não alinha o protocolo ou treinou com vídeos do teste | E4a (sem treino) + E4c (YOLO próprio) dispensam os dados deles |
| RAM do M1 (8 GB) | Sem extração de frames, sem treino local; grade do BoT-SORT com CMC no Kaggle se ficar lenta |
| Navios pequenos em 640 px (13,6% das caixas < 32² no original, cerca de 11 px depois do redimensionamento) | Reportar o APsmall; estudo de resolução (768/896) fica como trabalho futuro |
| CMC falha em água e céu com pouca textura | O próprio E5 mede isso; o controle negativo no Onshore detecta ruído |
| Prazo | Congelamento às 22h do dia 16; nada novo no dia 17 |

---

## 11. Mapeamento para os 4 blocos da apresentação

1. **Introdução (3 a 4 slides):**
   - Smart ports e MOT marítimo.
   - Desafios: alvos pequenos e distantes, ondas e reflexos, câmera embarcada, oclusão.
   - Rastreamento por detecção.
   - CNN × ViT (slide do professor + Dosovitskiy et al., 2020).
   - Objetivo e perguntas QP1 a QP3.
2. **Metodologia (5 a 6 slides):**
   - SMD: números, TrackGT com IDs, problemas do GT.
   - Divisão de Moosbauer, com a tabela 1.5.
   - Diagrama da pipeline (seção 2).
   - Escada SORT → ByteTrack → BoT-SORT, explicando a ideia de cada artigo.
   - RF-DETR/DINOv2 e onde entra o ViT.
   - Protocolo justo (R1 a R8), hipóteses e métricas (HOTA = √(DetA·AssA)).
3. **Implementação (3 a 4 slides):**
   - Ambiente (Kaggle T4 + M1).
   - Conversor TrackGT → MOT, com as regras e os distratores.
   - Detalhes do ajuste fino.
   - Tabela da configuração P.
   - Testes do avaliador (E0) como evidência de corretude.
4. **Resultados (5 a 7 slides):**
   - E1 (AP).
   - E2 em barras, decompondo em DetA e AssA.
   - E3, o oráculo e o gargalo.
   - E4, YOLO × ViT com IC.
   - E5, CMC.
   - FPS.
   - Quadros qualitativos e vídeo.
   - Limitações e ameaças.
   - Conclusões e trabalhos futuros: NIR, SMD-Plus + IDs, ReID ViT, resolução e tiling.

---

## 12. Suposições não verificadas (consolidadas)

- **S1:** as câmeras Onshore são fixas, sem pan ou zoom. Isso valida o controle negativo do CMC.
- **S2:** MVI_0799_OB não faz parte do split de Moosbauer. As pesquisas divergem.
- **S3:** os nomes exatos dos parâmetros e flags do `trackers` 2.7.1 (`lost_track_buffer`, `track_activation_threshold`, `minimum_iou_threshold`, `enable_cmc`, `--metrics`); trilhas não confirmadas saem com `tracker_id = -1`; `lost_track_buffer=1` equivale ao max_age=1; e o tratamento de distratores do `trackers eval` é igual ao do TrackEval. Tudo foi lido no código pela pesquisa, mas nada foi executado; o E0 e a etapa 1 confirmam.
- **S4:** viabilidade de treinar RF-DETR em MPS no M1 (descartada por precaução).
- **S5:** caminho de montagem do dataset no Kaggle e compatibilidade da imagem atual (Python e torch) com `rfdetr` 1.13.
- **S6:** formato de dataset e argumentos de `train`/`predict` do `rfdetr` (`resolution`; se exige pasta `test/`; carregador YOLO).
- **S7:** tempo de ajuste fino e de inferência na T4 (extrapolado).
- **S8:** 30 fps em todos os vídeos (verificado em 6 de 81).
- **S9:** o Grupo 3 aceita o protocolo comum e o professor aceita o RF-DETR (DINOv2) como "ViT". O RT-DETR precisaria ser apresentado como híbrido.
- **S10:** o ReID DINOv2 genérico distingue embarcações pequenas (mediana de cerca de 74×74 px ampliada para 224).

---

## 13. Referências principais

- Bewley et al., SORT, ICIP 2016.
- Zhang et al., ByteTrack, ECCV 2022.
- Aharon, Orfaig e Bobrovsky, BoT-SORT, arXiv:2206.14651, 2022.
- Dosovitskiy et al., ViT, 2020 (ICLR 2021).
- Oquab et al., DINOv2, 2023.
- RF-DETR (Roboflow, ICLR 2026; github.com/roboflow/rf-detr).
- Zhao et al., RT-DETR, CVPR 2024; Lv et al., RT-DETRv2, arXiv:2407.17140.
- Prasad et al., SMD, IEEE T-ITS 2017.
- Moosbauer et al., CVPRW 2019.
- Kim et al., SMD-Plus, JMSE 10(3):377, 2022.
- Luiten et al., HOTA, IJCV 2021.
- Bernardin e Stiefelhagen, CLEAR MOT, 2008.
- Ristani et al., IDF1, 2016.
- Milan et al., MOT16, 2016.
- DMSORT, arXiv:2511.04128, 2025; MAAT, JMSE 14(8):738, 2026. Só como contexto, não comparáveis.

Arquivos citados:
- `/Users/juvenalbruno/Desktop/ViT/instructions.txt`
- `/Users/juvenalbruno/Desktop/ViT/artigos/` (SORT, ByteTrack, BoT-SORT e ViT em PDF)
- `/tmp/scratchpad/smdgt/` (126 .mat)
- `/tmp/scratchpad/scripts/trackgt_to_mot.py`
- `/tmp/scratchpad/scripts/split_stats2.py`
- `/tmp/scratchpad/scripts/per_video.py` (estatísticas por vídeo usadas acima)
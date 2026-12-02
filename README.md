**Causal Audio Transformer (CAT) per la Valutazione della SLA Bulbare**

Pipeline di Deep Learning e Audio Signal Processing per la classificazione automatica del grado di disartria nella Sclerosi Laterale Amiotrofica (SLA) a esordio bulbare, basata sull'adattamento dell'architettura **Causal Audio Transformer (CAT)** applicata al dataset clinico **VOC-ALS**.


Dataset

Il progetto utilizza il dataset pubblico **VOC-ALS** (`dataset/VOC-ALS.xlsx - VOC-ALS_Data.csv`), composto da **1.224 registrazioni vocali** raccolte da **153 soggetti** (102 pazienti affetti da SLA e 51 controlli sani), con **8 prove vocali** per individuo:

- **Fonazioni sostenute:** `phonationA`, `phonationE`, `phonationI`, `phonationO`, `phonationU`
- **Prove ritmico-articolatorie:** `rhythmPA`, `rhythmTA`, `rhythmKA`

Il task è formulato come **classificazione multiclasse su 5 stadi clinici** definiti a partire dal primo item della scala **ALSFRS-R**:
`0` Healthy Controls · `1` Non-Dysarthric · `2` Mild-Dysarthric · `3` Moderate-Dysarthric · `4` Severe-Dysarthric (classe fortemente minoritaria con soli 5 pazienti).



Pipeline e Metodologia

1. Pre-elaborazione audio ed esplorazione iniziale
- Rimozione automatica dei silenzi iniziali e finali tramite `librosa.effects.trim` (`top_db=20`) e salvataggio del corpus normalizzato in `code/Vocali_trimmed/` con SoundFile.
- Generazione di spettrogrammi STFT e Mel (128 bande, scala dB) organizzati per categoria vocale in `spettrogrammi/`.
- Estrazione esplorativa di embedding tramite **VGGish** (Torch Hub) e proiezione con **PCA** / **t-SNE** per l'analisi preliminare dei cluster nello spazio delle feature.

2. Estrazione feature multi-risoluzione (MRMF)
- Applicazione della **Short-Time Fourier Transform (STFT)** su tre finestre temporali complementari (`1024`, `2048`, `4096` campioni).
- Doppia mappatura simultanea tramite **banchi di filtri lineari** (sensibili alla traiettoria delle formanti) e **banchi di filtri Mel** (128 bande, sensibili alla fatica articolatoria alle basse frequenze).
- Conversione logaritmica in **decibel (dB)** per stabilizzare i gradienti e aggiunta di **embedding posizionali**.

3. Architettura Causal Audio Transformer (CAT)
- **Strato di attenzione acustica a doppio ramo:** 12 teste di attenzione su embedding di dimensione `E = 768`, suddivise in due rami indipendenti (6 teste per il ramo lineare, 6 per il ramo Mel) tramite implementazione nativa PyTorch `scaled_dot_product_attention`, con gestione dinamica della lunghezza temporale e blocco Transformer (Pre-LayerNorm, MLP 4×, GELU, dropout `0.1`).
- **Ottimizzazione con loss multi-modulo:**
  - **Weighted Cross-Entropy:** pesi inversamente proporzionali alla frequenza delle classi per contrastare lo sbilanciamento del dataset.
  - **Reconstruction Loss:** blocco parallelo (MLP a 2 strati + 2 convoluzioni 2D) che vincola lo spazio latente a preservare le caratteristiche acustiche originali (MSE), riducendo l'overfitting.
  - **Causal Loss:** regolarizzazione geometrica dello spazio latente (lower bound PNS + similarità coseno) per avvicinare pazienti allo stesso stadio clinico e separare stadi differenti.

4. Strategia di Validazione
- **Stratified Group 5-Fold Cross-Validation** raggruppata per ID paziente, garantendo l'assenza totale di *data leakage* tra training e validation set.
- Valutazione su singola traccia (livello segmento) e aggregazione diagnostica per soggetto tramite **Majority Voting**.
- **Early Stopping** monitorato su **F1-Score Macro** e loss di validazione.

---

Risultati Sperimentali

Confronto tra la configurazione baseline (**Prova 1**) e la configurazione con pesatura delle classi (**Prova 2**):

| Metrica | Prova 1 (Baseline) | Prova 2 (Class Weighting) | Variazione |
| :--- | :---: | :---: | :---: |
| **Accuracy (segmento)** | 37,42% | 36,54% | -0,88% |
| **F1-Score Macro (segmento)** | 25,21% | **29,07%** | **+3,86%** |
| **Accuracy (paziente – Majority Voting)** | 41,83% | 39,76% | -2,07% |
| **F1-Score Macro (paziente – Majority Voting)** | 25,34% | **28,74%** | **+3,40%** |
| **Loss media globale** | 1,349 | 1,585 | — |

L'introduzione della pesatura inversa delle classi aumenta la loss media (per effetto della penalità più severa sugli errori nelle classi rare), ma produce un incremento netto dell'**F1-Score Macro** sia a livello di segmento (+3,86%) sia a livello di paziente (+3,40%), mitigando il bias verso le classi maggioritarie. Il valore assoluto resta vincolato dalla scarsità di campioni nella classe più grave (`Severe-Dysarthric`, 5 pazienti totali, pari a 1 solo paziente per fold di validazione).

---

Tecnologie utilizzate

| Area | Tecnologie |
| :--- | :--- |
| **Linguaggio** | Python |
| **Deep Learning & Architetture** | PyTorch, Causal Audio Transformer (CAT / ViT), CNN 2D, VGGish (Torch Hub) |
| **Audio Signal Processing** | Librosa (STFT, Mel-Spectrogram, trimming), SoundFile |
| **Data Analysis & Validazione** | pandas, NumPy, scikit-learn (Stratified Group K-Fold, PCA, t-SNE) |
| **Visualizzazione** | Matplotlib |

---

## Struttura della repository

```text
FVAB-SLA--Dysarthria/
├── dataset/
│   └── VOC-ALS.xlsx - VOC-ALS_Data.csv
├── code/
│   ├── analyse.py
│   ├── Vocali/                 # registrazioni audio originali
│   └── Vocali_trimmed/         # registrazioni prive dei silenzi
├── spettrogrammi/
│   ├── phonationA/ ... phonationU/
│   └── rhythmPA/ rhythmTA/ rhythmKA/
├── conversione.py              # conversione audio e spettrogrammi
├── visualizza.py               # visualizzazione segnali e spettrogrammi
└── README.md

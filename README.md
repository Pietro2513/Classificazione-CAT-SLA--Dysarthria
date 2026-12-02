# FVAB-SLA--Dysarthria

## Obiettivo del progetto

Questo progetto esplora una pipeline per il riconoscimento e la classificazione del grado di disartria derivante dalla Sclerosi Laterale Amiotrofica (SLA). L'obiettivo finale è sviluppare un modello in grado di stimare il livello di gravità a partire da campioni vocali registrati da pazienti.

## Stato attuale dello sviluppo

La repository contiene una prima fase sperimentale: acquisizione e organizzazione del dataset, pulizia dei segnali audio, conversione degli audio in rappresentazioni spettrali ed estrazione preliminare di vettori caratteristici.

## Pipeline sviluppata

### 1. Raccolta e organizzazione dei dati

Il dataset principale è il file `dataset/VOC-ALS.xlsx - VOC-ALS_Data.csv`, contenente i dati del progetto VOC-ALS. Gli audio sono organizzati in categorie coerenti con il tipo di esercizio vocale:

- `phonationA`, `phonationE`, `phonationI`, `phonationO`, `phonationU`: fonazioni prolungate delle vocali;
- `rhythmPA`, `rhythmTA`, `rhythmKA`: prove ritmico-articolatorie.

Le registrazioni originali sono conservate in `code/Vocali/`, mentre i dati elaborati e le relative visualizzazioni sono separati nelle directory dedicate.

### 2. Pre-elaborazione dei segnali audio

In `code/analyse.py` viene caricato un campione audio con Librosa e il segnale viene visualizzato nel dominio tempo-frequenza. La fase di pre-elaborazione comprende:

- rimozione delle porzioni iniziali e finali di silenzio con `librosa.effects.trim`;
- configurazione della soglia di rimozione del silenzio a `top_db=20`;
- riscrittura degli audio ripuliti in `code/Vocali_trimmed/` tramite SoundFile.

Questa fase produce una seconda versione del corpus più uniforme, senza i periodi silenziosi più evidenti.

### 3. Conversione degli audio in spettrogrammi

Il progetto è stato esteso alla generazione di rappresentazioni visive dei segnali. Sono presenti output spettrogrammici organizzati per categoria in `spettrogrammi/`, suddivisi nelle stesse otto prove vocali presenti nel dataset audio.

La pipeline Python utilizza:

- STFT (`librosa.stft`) per ottenere la distribuzione delle frequenze nel tempo;
- conversione in scala dei decibel;
- spettrogramma Mel con 128 bande Mel tramite `librosa.feature.melspectrogram`;
- conversione in decibel tramite `librosa.power_to_db`.

### 4. Estrazione delle caratteristiche

Gli spettrogrammi Mel rappresentano l'input per una fase sperimentale di feature extraction basata sulla rete VGGish. In `code/analyse.py` il modello viene caricato da Torch Hub con:

```python
model = torch.hub.load('harritaylor/torchvggish', 'vggish')
```

Il modello viene posto in modalità valutazione e utilizzato per estrarre un vettore caratteristico da un audio ripulito. Questo passo trasforma i dati vocali in rappresentazioni numeriche compatibili con successivi metodi di classificazione o analisi.

### 5. Visualizzazione e riduzione della dimensionalità

Per esplorare visivamente i vettori estratti vengono applicate tecniche di riduzione della dimensionalità:

- PCA a due componenti con scikit-learn;
- TSNE importato come possibile ulteriore metodo di visualizzazione.

Le componenti risultanti possono essere rappresentate con Matplotlib e permettono di verificare eventuali raggruppamenti o pattern nei dati.

## Tecnologie utilizzate

| Area | Tecnologie |
|---|---|
| Linguaggio | Python |
| Elaborazione tabellare | pandas, NumPy |
| Analisi e elaborazione audio | Librosa, SoundFile |
| Rappresentazione visiva | Matplotlib |
| Deep learning | PyTorch, modello VGGish da Torch Hub |
| Riduzione dimensionale | scikit-learn (PCA, t-SNE) |
| Ambiente di sviluppo | Visual Studio Code, ambiente virtuale Python |
| Dati | CSV, WAV e Excel compatibile / VOC-ALS |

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
├── conversione.py              # supporto alla conversione
├── visualizza.py               # supporto alla visualizzazione
└── README.md
```

## Avanzamento complessivo

1. Definizione del problema: previsione del grado di disartria associato alla SLA.
2. Organizzazione del dataset VOC-ALS e delle prove vocali.
3. Acquisizione e separazione degli audio originali per tipo di esercizio.
4. Rimozione dei silenzi dai segnali.
5. Conversione degli audio in spettrogrammi STFT e Mel.
6. Estrazione preliminare di embedding tramite VGGish.
7. Esplorazione dei vettori tramite PCA e rappresentazioni grafiche.

## Sviluppi successivi

Restano da completare le fasi decisive della pipeline:

- addestramento di un classificatore o regressore sul grado di disartria;
- associazione formale dei vettori audio alle etichette cliniche presenti nel dataset;
- definizione di una suddivisione train/validation/test senza data leakage;
- confronto tra modelli e ottimizzazione degli iperparametri;
- valutazione con metriche appropriate e analisi degli errori;
- creazione di script eseguibili e documentazione dei requisiti software;
- eventuale esportazione del modello finale e di una procedura di inferenza.


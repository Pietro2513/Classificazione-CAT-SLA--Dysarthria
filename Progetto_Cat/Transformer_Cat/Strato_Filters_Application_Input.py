import torch
import torch.nn as nn
import torchaudio.transforms as T

# Definizione del modulo che permette di trattare tutti gli spettrogrammi contemporaneamente 
# cioè sullo stesso istante temporale (allineamento con vettori posizionali)
class MRMFFeatureExtractor(nn.Module):
    # Definizione delle dimensioni delle finestre per l'applicazione dei diversi filtri all'audio
    def __init__(self, sample_rate=32000, embed_dim=768, window_size=[1024, 2048, 4096], n_mels=128):
        super(MRMFFeatureExtractor, self).__init__()
        # Inizializzazione dei parametri
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.n_mels = n_mels
        self.K = len(window_size)
        self.K2 = self.K * 2  # 2 varianti per ogni risoluzione: Spettrogramma Lineare e Mel Spettrogramma

        # Trasformata di Fourier a finestre di dimensione diversa per estrarre caratteristiche a diverse scale temporali
        self.spectrogram = nn.ModuleList([
            T.Spectrogram(n_fft=ws, hop_length=ws // 2, power=2.0) for ws in window_size
        ])
        
        # Modulo per estrarre i Mel Spectrograms nativi per ciascuna risoluzione a partire dall'audio grezzo
        self.mel_spectrogram = nn.ModuleList([
            T.MelSpectrogram(sample_rate=sample_rate, n_fft=ws, hop_length=ws // 2, n_mels=n_mels) for ws in window_size
        ])
        
        # Proiettiamo la dimensione delle frequenze (n_mels) alla dimensione dell'embedding del Transformer
        self.proj = nn.Linear(n_mels, embed_dim) 
        
        #si tagliano altri silenzi introdotti che potrebbero distogliere la magnitudo della frequenza
        self.to_db = T.AmplitudeToDB(stype='power', top_db=80.0)
        # Configurazione parametri per ottenere i vettori posizionali 3D tramite broadcasting pulito
        self.pe_time = nn.Parameter(torch.zeros(1, 2000, 1, embed_dim)) # Supporta fino a 2000 frame temporali
        self.pe_res = nn.Parameter(torch.zeros(1, 1, self.K2, embed_dim))

    def forward(self, x):
        # Assicuriamoci che l'input abbia la forma corretta [Batch, Audio_Samples]
        if x.dim() == 3:
            x = x.squeeze(1) # Rimuove l'eventuale dimensione del canale se presente singola
            
        x_mr = []
        x_mel = []
        
        # Estraiamo le caratteristiche lineari e mel per ciascuna risoluzione direttamente dall'audio grezzo
        for spec, mel_spec in zip(self.spectrogram, self.mel_spectrogram):
            s_lin = spec(x)     # Formato: [B, F_lineare, T_i]
            s_m = mel_spec(x)   # Formato: [B, n_mels, T_i]

            s_lin = self.to_db(s_lin + 1e-7)
            s_m = self.to_db(s_m + 1e-7)

            x_mr.append(s_lin)
            x_mel.append(s_m)

        # Determiniamo la dimensione temporale di riferimento basandoci sulla prima risoluzione
        target_T = x_mr[0].shape[-1]
        
        # Allineamento e interpolazione delle caratteristiche alla stessa dimensione spaziale (n_mels, target_T)
        x_mr_aligned = []
        x_mel_aligned = []
        
        for s_lin, s_m in zip(x_mr, x_mel):
            # Risoluzione del bug frequenza/tempo: portiamo lo spettrogramma lineare a [B, n_mels, target_T]
            s_lin_interp = torch.nn.functional.interpolate(
                s_lin.unsqueeze(1), size=(self.n_mels, target_T), mode='bilinear', align_corners=False
            ).squeeze(1)
            
            # Allineamento temporale dello spettrogramma mel a [B, n_mels, target_T]
            s_m_interp = torch.nn.functional.interpolate(
                s_m.unsqueeze(1), size=(self.n_mels, target_T), mode='bilinear', align_corners=False
            ).squeeze(1)
            
            x_mr_aligned.append(s_lin_interp)
            x_mel_aligned.append(s_m_interp)

        # Combina tutti i filtri in un unico stack ordinato: [B, K2, n_mels, target_T]
        x_mrmf = torch.stack(x_mr_aligned + x_mel_aligned, dim=1)
        B, K2, F, T_dim = x_mrmf.shape

        # Permutiamo in [B, T_dim, K2, F] per allineare l'asse delle frequenze all'ultimo posto prima del Linear Layer
        x_mrmf = x_mrmf.permute(0, 3, 1, 2)
        
        # Proiezione del vettore di caratteristiche alla dimensione dell'embedding [B, T_dim, K2, embed_dim]
        embeddings = self.proj(x_mrmf)

        # Aggiunta dei vettori posizionali 3D (Tempo e Risoluzione/Filtro) sfruttando il broadcasting nativo di PyTorch
        pe_time = self.pe_time[:, :T_dim, :, :]
        pe_res = self.pe_res[:, :, :K2, :]
        
        embeddings = embeddings + pe_time + pe_res

        # Reshape finale: appiattiamo la griglia bidimensionale (Tempo * Risoluzioni) in una sequenza lineare di token per il Transformer
        embeddings = embeddings.reshape(B, T_dim * K2, self.embed_dim)

        
        return embeddings, x_mrmf, T_dim
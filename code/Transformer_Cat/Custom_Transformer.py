import torch
import torch.nn as nn
from Strato_Filters_Application_Input import MRMFFeatureExtractor
from Strato_Attenzione_Acustica import AcousticAttentionBlock
from Strato_Modulo_Causale import ReconstructionBlock

class CustomTransformer(nn.Module):
    def __init__(self, num_classes, depth=2, embed_dim=768, num_heads=12, n_mels=128):
        super(CustomTransformer, self).__init__()
        self.embed_dim = embed_dim
        self.n_mels = n_mels
        self.K2 = 6 # 3 risoluzioni STFT + 3 Mel
        
        # 1. Modulo di estrazione caratteristiche MRMF [cite: 9]
        self.mrmf = MRMFFeatureExtractor(sample_rate=32000, embed_dim=embed_dim, window_size=[512,1024,2048], n_mels=n_mels)
        
        # 2. Stack di blocchi di Attenzione Acustica [cite: 45]
        self.blocks = nn.ModuleList([
            AcousticAttentionBlock(embed_dim=embed_dim, num_heads=num_heads)
            for _ in range(depth)
        ])
        
        # 3. Classificatore Finale (Pooling della sequenza + Linear layer) [cite: 57]
        self.ln = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)
        
        # Blocco di Ricostruzione Causale [cite: 53]
        self.reconstruction_block = ReconstructionBlock(embed_dim=embed_dim, n_mels=n_mels, K2=self.K2)

    def forward(self, x):
        # Input x: onde sonore grezze (Batch, Campioni)
        
        # Estrazione embedding e lo spettrogramma target originale (grazie alla modifica nel Passo 1)
        features, x_target = self.mrmf(x) 
        
        # Calcoliamo dinamicamente T_dim
        T_dim = features.shape[1] // self.K2
        
        # Passaggio attraverso i blocchi di Attenzione Acustica [cite: 86]
        for block in self.blocks:
            features = block(features, T_dim, K_res=3)
            
        # Conserviamo le feature latenti (Z) prima del pooling per il modulo causale 
        z_latent = features 
        
        # Applichiamo la normalizzazione e il Global Average Pooling per la classificazione
        features_norm = self.ln(features)
        out_pooled = features_norm.mean(dim=1)
        
        # Verdetto finale delle classi (Logits per la Cross Entropy) [cite: 57]
        logits = self.classifier(out_pooled)
        
        # Se siamo in fase di addestramento, eseguiamo la ricostruzione causale 
        if self.training:
            reconstructed_X = self.reconstruction_block(z_latent, T_dim)
            # Restituiamo tutto il necessario per calcolare le loss composte del paper CAT 
            return logits, reconstructed_X, x_target, z_latent
        
        # In fase di valutazione (eval) restituiamo solo i logits per velocità
        return logits
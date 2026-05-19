import torch
import torch.nn as nn
from Strato_Filters_Application_Input import MRMFFeatureExtractor
from Strato_Attenzione_Acustica import AcousticAttentionBlock

class CustomTransformer(nn.Module):
    def __init__(self, num_classes, depth=2, embed_dim=768, num_heads=12):
        super(CustomTransformer, self).__init__()
        
        # 1. Modulo di estrazione caratteristiche MRMF del tuo collega 
        self.mrmf = MRMFFeatureExtractor(sample_rate=32000, embed_dim=embed_dim, window_size=[512,1024,2048], n_mels=128)
        
        # 2. Stack di blocchi di Attenzione Acustica (profondità 'depth' personalizzabile) [cite: 45]
        self.blocks = nn.ModuleList([
            AcousticAttentionBlock(embed_dim=embed_dim, num_heads=num_heads)
            for _ in range(depth)
        ])
        
        # 3. Classificatore Finale (Pooling della sequenza + Linear layer) [cite: 57]
        self.ln = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # Input x: onde sonore grezze (Batch, Campioni)
        
        # Estrazione embedding e vettori posizionali tramite MRMF [cite: 85]
        # Nota: per far funzionare l'attenzione dobbiamo sapere quanti istanti temporali (T_dim) sono usciti
        # Modifichiamo leggermente la chiamata per ottenere le feature.
        features = self.mrmf(x) 
        
        # Calcoliamo dinamicamente T_dim sapendo che K2 = 6 (3 risoluzioni stft + 3 mel)
        # Seq_Len = T_dim * 6 -> T_dim = Seq_Len // 6
        T_dim = features.shape[1] // 6
        
        # Passaggio attraverso i blocchi di Attenzione Acustica [cite: 86]
        for block in self.blocks:
            features = block(features, T_dim, K_res=3)
            
        features = self.ln(features)
        
        # Global Average Pooling sulla sequenza per la classificazione
        out = features.mean(dim=1)
        
        # Verdetto finale delle classi [cite: 57]
        return self.classifier(out)
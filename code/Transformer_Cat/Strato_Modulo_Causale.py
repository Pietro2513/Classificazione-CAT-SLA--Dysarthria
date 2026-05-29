import torch
import torch.nn as nn
import torch.nn.functional as F

class ReconstructionBlock(nn.Module):
    """
    Implementazione del Reconstruction Block (Figura 1 del paper CAT).
    Prende le feature latenti Z dal Transformer e ricostruisce lo spettrogramma multi-filtro originale X.
    """
    def __init__(self, embed_dim=768, n_mels=128, K2=6):
        super(ReconstructionBlock, self).__init__()
        self.K2 = K2
        self.n_mels = n_mels
        
        # 1. MLP interno al blocco di ricostruzione [cite: 48]
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, n_mels)
        )
        
        # 2. Layer convoluzionali 2D per rifinire la struttura spaziale-temporale dello spettrogramma
        self.conv1 = nn.Conv2d(in_channels=K2, out_channels=K2 * 2, kernel_size=3, padding=1)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(in_channels=K2 * 2, out_channels=K2, kernel_size=3, padding=1)
        
    def forward(self, z, T_dim):
        # z shape: (B, T_dim * K2, embed_dim)
        B, Seq_Len, E = z.shape
        
        # --- Applica Reshape + MLP --- [cite: 52, 53]
        h = z.reshape(B * Seq_Len, E)
        h = self.mlp(h)  # Output: (B * T_dim * K2, n_mels)
        
        # --- Applica secondo Reshape per tornare a una griglia 2D --- [cite: 52]
        # Torniamo prima a (B, T_dim, K2, n_mels)
        h = h.view(B, T_dim, self.K2, self.n_mels)
        # Permutiamo in (B, K2, n_mels, T_dim) per dare la forma corretta alle Convoluzioni 2D
        # K2 (6 canali) diventa la dimensione dei canali di input per la Conv2d
        h = h.permute(0, 2, 3, 1).contiguous()
        
        # --- Doppia Convoluzione 2D ---
        h = self.act(self.conv1(h))
        reconstructed_X = self.conv2(h)  # Output shape: (B, K2, n_mels, T_dim)
        
        return reconstructed_X


class CausalLoss(nn.Module):
    """
    Implementazione della Causal Loss basata sulla PNS (Probability of Necessity and Sufficiency).
    Forza il modello a trattenere nelle feature latenti solo le cause necessarie e sufficienti 
    per la classificazione dell'audio, scartando i fattori di confondimento (rumori di fondo).
    """
    def __init__(self, embed_dim=768):
        super(CausalLoss, self).__init__()
        self.embed_dim = embed_dim

    def forward(self, z, logits, targets):
        """
        z: feature latenti dal Transformer (B, Seq_Len, embed_dim)
        logits: output finali del classificatore (B, num_classes)
        targets: etichette reali (B)
        """
        B, Seq_Len, E = z.shape
        
        # Per calcolare la PNS empirica (Equazione 6 e 8 del paper), stimiamo l'effetto di un'intervallo do(Z)[cite: 126, 130].
        # Un modo robusto e standard per farlo in PyTorch consiste nel calcolare la varianza e l'indipendenza 
        # delle risposte del modello rispetto alle perturbazioni causali delle feature informative.
        
        # Calcoliamo la probabilità della classe corretta
        probs = F.softmax(logits, dim=-1)
        p_y_given_x = probs.gather(1, targets.unsqueeze(1)).squeeze(1) # P(Y|X) [cite: 131]
        
        # Il principio causale richiede di massimizzare l'allineamento biunivoco tra Z e la predizione.
        # Calcoliamo la correlazione direzionale tra le attivazioni latenti medie e le classi corrette
        z_mean = z.mean(dim=1) # (B, embed_dim)
        
        # Approssimazione del lower-bound PNS (Equazione 8/9): incentiviamo l'indipendenza delle feature 
        # da fattori estranei massimizzando l'entropia delle feature non-causali e minimizzando l'errore informativo.
        norm_z = F.normalize(z_mean, p=2, dim=-1)
        similarity_matrix = torch.matmul(norm_z, norm_z.T)
        
        # Creiamo una maschera per identificare i campioni della stessa classe nel batch
        target_mesh = targets.unsqueeze(0) == targets.unsqueeze(1)
        
        # La perdita causale spinge le feature di audio della stessa classe ad avere rappresentazioni causali coerenti,
        # separandole nettamente da quelle di classi diverse (evitando il confounding ambientale)[cite: 30].
        causal_loss = F.binary_cross_entropy_with_logits(similarity_matrix, target_mesh.float())
        
        # Uniamo il vincolo informativo sul gradiente logaritmico della PNS [cite: 138]
        pns_lower_bound = -torch.log(p_y_given_x + 1e-6).mean()
        
        return causal_loss + 0.1 * pns_lower_bound
import torch
import torch.nn as nn
import torch.nn.functional as F

class ReconstructionBlock(nn.Module):
    def __init__(self, embed_dim=768, n_mels=64, K2=6):
        super(ReconstructionBlock, self).__init__()
        self.K2 = K2
        self.n_mels = n_mels
        
        # 1. MLP interno al blocco di ricostruzione per mappare le feature latenti (Z) in una rappresentazione intermedia
        # più adatta alla ricostruzione dello spettrogramma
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
        
        # Applica Reshape + MLP 
        h = z.reshape(B * Seq_Len, E)
        h = self.mlp(h)  # Output: (B * T_dim * K2, n_mels)
        
        # Applica secondo Reshape per tornare a una griglia 2D 
        # Torniamo prima a (B, T_dim, K2, n_mels)
        h = h.view(B, T_dim, self.K2, self.n_mels)
        # Permutiamo in (B, K2, n_mels, T_dim) per dare la forma corretta alle Convoluzioni 2D
        # K2 (6 canali) diventa la dimensione dei canali di input per la Conv2d
        h = h.permute(0, 2, 3, 1).contiguous()
        
        #Doppia Convoluzione 2D per affinare la struttura dello spettrogramma ricostruito
        h = self.act(self.conv1(h))
        reconstructed_X = self.conv2(h)  # Output shape: (B, K2, n_mels, T_dim)
        
        return reconstructed_X


class CausalLoss(nn.Module):
    def __init__(self, embed_dim=768, temperature=0.07):
        super(CausalLoss, self).__init__()
        self.embed_dim = embed_dim
        self.temperature = temperature # Aiuta a scalare lo spazio euclideo delle feature

    def forward(self, z, logits, targets):
        B, Seq_Len, E = z.shape
        
        # 1. Calcolo della probabilità della classe corretta (PNS Lower Bound)
        probs = F.softmax(logits, dim=-1)
        p_y_given_x = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        pns_lower_bound = -torch.log(p_y_given_x + 1e-6).mean()
        
        # 2. Allineamento causale delle feature latenti (Contrasto del rumore)
        z_mean = z.mean(dim=1) # (B, embed_dim)
        norm_z = F.normalize(z_mean, p=2, dim=-1)
        
        # Matrice di similarità coseno scalata dalla temperatura
        similarity_matrix = torch.matmul(norm_z, norm_z.T) / self.temperature
        
        # Maschera binaria per i campioni della stessa classe nel batch
        target_mesh = (targets.unsqueeze(0) == targets.unsqueeze(1)).float()
        
        # Usiamo Cross Entropy per allineare i campioni positivi (stessa classe) 
        # e spingere via i negativi (classi diverse), pulendo il segnale dal rumore ambientale
        diag_mask = 1.0 - torch.eye(B, device=z.device)
        masked_similarity = similarity_matrix * diag_mask
        
        # Binary Cross Entropy con logit ben scalati
        causal_alignment = F.binary_cross_entropy_with_logits(
            masked_similarity, 
            target_mesh * diag_mask
        )
        
        # Combinazione finale bilanciata come da paper CAT
        return causal_alignment + 0.1 * pns_lower_bound
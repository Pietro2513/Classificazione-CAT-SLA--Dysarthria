import torch
import torch.nn as nn
import torch.nn.functional as F

class AcousticAttention(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12):
        super(AcousticAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        # Il paper richiede che le teste siano equamente distribuite tra i filtri [cite: 27]
        assert num_heads % 2 == 0, "Il numero di heads deve essere pari per dividerlo tra i filtri."
        self.heads_per_branch = num_heads // 2
        self.head_dim = embed_dim // num_heads
        
        # Proiezioni Q, K, V separate per lo Spettrogramma Lineare (Linear Branch) [cite: 112]
        self.q_linear = nn.Linear(embed_dim, embed_dim // 2)
        self.k_linear = nn.Linear(embed_dim, embed_dim // 2)
        self.v_linear = nn.Linear(embed_dim, embed_dim // 2)
        
        # Proiezioni Q, K, V separate per il Mel-Spectrogram (Mel Branch) [cite: 112]
        self.q_mel = nn.Linear(embed_dim, embed_dim // 2)
        self.k_mel = nn.Linear(embed_dim, embed_dim // 2)
        self.v_mel = nn.Linear(embed_dim, embed_dim // 2)
        
        # Proiezione lineare finale dopo la concatenazione [cite: 58, 64]
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, x_flattened, T_dim, K_res=3):
        # x_flattened shape: (B, T_dim * K2, embed_dim) dove K2 = 6 (3 Lineari + 3 Mel)
        B, Seq_Len, E = x_flattened.shape
        K2 = 2 * K_res 
        
        # 1. Ricostruiamo la griglia temporale per separare i filtri
        x = x_flattened.view(B, T_dim, K2, E)
        
        # Separazione: primi K_res sono Lineari, gli altri K_res sono Mel
        x_lin = x[:, :, :K_res, :].reshape(B, T_dim * K_res, E)
        x_mel = x[:, :, K_res:, :].reshape(B, T_dim * K_res, E)
        
        # --- STREAM 1: LINEAR ATTENTION --- [cite: 112]
        ql = self.q_linear(x_lin).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        kl = self.k_linear(x_lin).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        vl = self.v_linear(x_lin).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        
        # Scaled Dot-Product efficiente di PyTorch [cite: 59]
        out_lin = F.scaled_dot_product_attention(ql, kl, vl)
        out_lin = out_lin.permute(0, 2, 1, 3).contiguous().view(B, T_dim, K_res, -1)
        
        # --- STREAM 2: MEL ATTENTION --- [cite: 112]
        qm = self.q_mel(x_mel).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        km = self.k_mel(x_mel).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        vm = self.v_mel(x_mel).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        
        out_mel = F.scaled_dot_product_attention(qm, km, vm)
        out_mel = out_mel.permute(0, 2, 1, 3).contiguous().view(B, T_dim, K_res, -1)
        
        # 2. Concatenazione lungo la dimensione dei canali dei filtri (C_c nel grafico del paper) [cite: 64]
        out_combined = torch.cat([out_lin, out_mel], dim=2) # Torna a (B, T_dim, K2, E//2)
        out_combined = out_combined.view(B, Seq_Len, E)     # Ritrasformiamo in sequenza 1D
        
        # 3. Proiezione Lineare Finale [cite: 58]
        return self.out_proj(out_combined)


class AcousticAttentionBlock(nn.Module):
    """ Blocco Transformer completo come da Figura 1 del paper """ [cite: 45]
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super(AcousticAttentionBlock, self).__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = AcousticAttention(embed_dim, num_heads)
        self.ln2 = nn.LayerNorm(embed_dim)
        
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x, T_dim, K_res=3):
        # Connessione residuale + Attenzione Acustica [cite: 45]
        x = x + self.attn(self.ln1(x), T_dim, K_res)
        # Connessione residuale + MLP [cite: 45]
        x = x + self.mlp(self.ln2(x))
        return x
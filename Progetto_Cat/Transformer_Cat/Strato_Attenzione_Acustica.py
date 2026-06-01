import torch
import torch.nn as nn
import torch.nn.functional as F

class AcousticAttention(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12):
        super(AcousticAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        
        assert num_heads % 2 == 0, "Il numero di heads deve essere pari per dividerlo tra i filtri."
        self.heads_per_branch = num_heads // 2
        self.head_dim = embed_dim // num_heads
        
        # Proiezioni Q, K, V separate (Ramo Lineare)
        self.q_linear = nn.Linear(embed_dim, embed_dim // 2)
        self.k_linear = nn.Linear(embed_dim, embed_dim // 2)
        self.v_linear = nn.Linear(embed_dim, embed_dim // 2)
        
        # Proiezioni Q, K, V separate (Ramo Mel)
        self.q_mel = nn.Linear(embed_dim, embed_dim // 2)
        self.k_mel = nn.Linear(embed_dim, embed_dim // 2)
        self.v_mel = nn.Linear(embed_dim, embed_dim // 2)
        
        # Proiezione lineare finale che ricompone lo spazio embed_dim
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, x_flattened, T_dim, K_res=3):
        B, Seq_Len, E = x_flattened.shape
        K2 = 6

        # Ricalcolo geometrico sicuro del tempo basato sulla vera lunghezza della sequenza
        T_dim = Seq_Len // K2  
        
        # 1. Separazione spaziale dei canali acustici
        x = x_flattened.view(B, T_dim, K2, E)
        
        x_lin = x[:, :, :K_res, :].reshape(B, T_dim * K_res, E)
        x_mel = x[:, :, K_res:, :].reshape(B, T_dim * K_res, E)
        
        # --- STREAM 1: LINEAR ATTENTION ---
        ql = self.q_linear(x_lin).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        kl = self.k_linear(x_lin).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        vl = self.v_linear(x_lin).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        
        out_lin = F.scaled_dot_product_attention(ql, kl, vl)
        # Portiamo a forma: [B, T_dim * K_res, embed_dim // 2]
        out_lin = out_lin.permute(0, 2, 1, 3).contiguous().view(B, T_dim * K_res, -1)
        
        # --- STREAM 2: MEL ATTENTION ---
        qm = self.q_mel(x_mel).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        km = self.k_mel(x_mel).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        vm = self.v_mel(x_mel).view(B, -1, self.heads_per_branch, self.head_dim).permute(0, 2, 1, 3)
        
        out_mel = F.scaled_dot_product_attention(qm, km, vm)
        # Portiamo a forma: [B, T_dim * K_res, embed_dim // 2]
        out_mel = out_mel.permute(0, 2, 1, 3).contiguous().view(B, T_dim * K_res, -1)
        
        # 2. CORREZIONE FONDAMENTALE: Concatenazione sulla dimensione delle FEATURE (dim=2)
        # Unendo due tensori da 384 canali otteniamo esattamente 768 canali (E)
        out_combined = torch.cat([out_lin, out_mel], dim=2) # Shape: [B, T_dim * K_res, E]
        
        # Riportiamo la sequenza alla granularità nativa di K2 (moltiplicando/adeguando per la connessione residua)
        # Per farlo combaciare perfettamente con x_flattened di partenza:
        out_combined = out_combined.view(B, T_dim, K_res, E)
        # Raddoppiamo i campioni sui canali per simulare K2
        out_combined = torch.cat([out_combined, out_combined], dim=2).view(B, Seq_Len, E)
        
        # 3. Proiezione Lineare Finale
        return self.out_proj(out_combined)


class AcousticAttentionBlock(nn.Module):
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
        # Ora l'output di self.attn avrà ESATTAMENTE la stessa shape di x
        x = x + self.attn(self.ln1(x), T_dim, K_res)
        x = x + self.mlp(self.ln2(x))
        return x
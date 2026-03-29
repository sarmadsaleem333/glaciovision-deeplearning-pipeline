import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionTransformer(nn.Module):
    def __init__(self, model_dim, num_layers=2, nhead=4):
        super().__init__()
        self.proj = nn.Linear(2 * model_dim, model_dim)  
        encoder_layer = nn.TransformerEncoderLayer(d_model=model_dim, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.future_token = nn.Parameter(torch.randn(1, 1, model_dim))
        self.project = nn.Linear(2 * model_dim, model_dim)

    def forward(self, image_feats, climate_feats):
        B, T, D = image_feats.shape
        
        fused = torch.cat([image_feats, climate_feats], dim=-1)  

       
        pos = torch.arange(T, device=fused.device).unsqueeze(0).unsqueeze(-1)  
        div_term = torch.exp(torch.arange(0, D, 2, device=fused.device) * (-torch.log(torch.tensor(10000.0)) / D))
        pe = torch.zeros(1, T, D, device=fused.device)
        pe[0, :, 0::2] = torch.sin(pos * div_term)
        pe[0, :, 1::2] = torch.cos(pos * div_term)

        fused = fused + pe  

        future_token = self.future_token.repeat(B, 1, 1)  
        sequence = torch.cat([fused, future_token], dim=1)  

        out = self.transformer_encoder(sequence.transpose(0, 1)).transpose(0, 1)  
        return out[:, -1]  
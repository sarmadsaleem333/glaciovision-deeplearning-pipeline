import torch
import torch.nn as nn
import torch.nn.functional as F

class ClimateEncoder(nn.Module):
    def __init__(self, climate_dim, model_dim, num_layers=2, nhead=4):
        super().__init__()
        self.embedding = nn.Linear(climate_dim, model_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=model_dim, nhead=nhead)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)


    def forward(self, x):
        B, T, M, F = x.shape 
        x = x.view(B * T, M, F)
        x = self.embedding(x)  

      
        pos = torch.arange(M, device=x.device).unsqueeze(0).unsqueeze(-1)  # (1, M, 1)
        div_term = torch.exp(torch.arange(0, x.size(-1), 2, device=x.device) * (-torch.log(torch.tensor(10000.0)) / x.size(-1)))
        pe = torch.zeros(1, M, x.size(-1), device=x.device)
        pe[0, :, 0::2] = torch.sin(pos * div_term)
        pe[0, :, 1::2] = torch.cos(pos * div_term)

        x = x + pe  

        x = self.transformer_encoder(x.transpose(0, 1)).transpose(0, 1)  
        x = x.mean(dim=1) 
        x = x.view(B, T, -1)
        return x
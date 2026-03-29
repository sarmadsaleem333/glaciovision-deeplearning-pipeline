import torch
import torch.nn as nn
import torch.nn.functional as F
from Model.FusionTrasformer import FusionTransformer
from Model.ClimateEncoder import ClimateEncoder
from Model.GlacierDecoder import GlacierDecoder
from Model.CNNEncoder import CNNEncoder



class GlacierPredictionModel(nn.Module):
    def __init__(self, img_channels=10, climate_factors=12, model_dim=256):
        super().__init__()
        self.cnn = CNNEncoder(in_channels=img_channels, out_dim=model_dim)
        self.climate_encoder = ClimateEncoder(climate_dim=climate_factors, model_dim=model_dim)
        self.fusion_transformer = FusionTransformer(model_dim=model_dim)
        self.decoder = GlacierDecoder(input_dim=model_dim)

    def forward(self, image_seq, climate_seq):
        B, T, C, H, W = image_seq.shape  

        image_feats = []
        skip_feats_list = []
        for t in range(T):
            img_feat, skips = self.cnn(image_seq[:, t])  
            image_feats.append(img_feat)
            skip_feats_list.append(skips)
        image_feats = torch.stack(image_feats, dim=1)

        climate_feats = self.climate_encoder(climate_seq) 

        temporal_feat = self.fusion_transformer(image_feats, climate_feats) 

        last_skips = skip_feats_list[-1]  
        dem, mask = self.decoder(temporal_feat, last_skips)  
        return dem, mask

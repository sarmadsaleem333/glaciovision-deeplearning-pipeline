import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34
from torchvision.ops import FeaturePyramidNetwork


class CNNEncoder(nn.Module):
    def __init__(self, in_channels, out_dim):
        super().__init__()
        backbone = resnet34(pretrained=True)

        
        if in_channels != 3:
            self.input_conv = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            with torch.no_grad():
                self.input_conv.weight[:, :3] = backbone.conv1.weight.clone()
        else:
            self.input_conv = backbone.conv1

        # resnet34 layers 
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  
        self.layer2 = backbone.layer2 
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # FPN to unify channel dims to 256
        self.fpn = FeaturePyramidNetwork(in_channels_list=[64, 128, 256, 512], out_channels=256)

        # Output Embedding
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, out_dim)

    def forward(self, x):  
        x = self.input_conv(x)  
        x = self.bn1(x)
        x = self.relu(x)
        c1 = self.maxpool(x)     

        c2 = self.layer1(c1)    
        c3 = self.layer2(c2) 
        c4 = self.layer3(c3)     
        c5 = self.layer4(c4)     

        fpn_features = self.fpn({'layer1': c2, 'layer2': c3, 'layer3': c4, 'layer4': c5})
       

        top_feature = fpn_features['layer4']  
        pooled = self.adaptive_pool(top_feature)  
        x = pooled.view(pooled.size(0), -1) 
        x = self.fc(x)

        skip_features = (fpn_features['layer1'], fpn_features['layer2'], fpn_features['layer3'], fpn_features['layer4'])
      
        return x, skip_features
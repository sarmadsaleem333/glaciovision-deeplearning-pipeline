import torch
import torch.nn as nn
import torch.nn.functional as F

class GlacierDecoder(nn.Module):
    def __init__(self, input_dim=256, skip_channels=256):
        super().__init__()
        self.fc = nn.Linear(input_dim, skip_channels * 8 * 8)

        # Upsampling layers
        self.up1 = nn.ConvTranspose2d(skip_channels, skip_channels, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(skip_channels * 2, skip_channels, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(skip_channels * 2, skip_channels // 2, kernel_size=2, stride=2)

        # DEM branch
        self.up4_dem = nn.ConvTranspose2d(skip_channels // 2 + skip_channels, skip_channels // 4, kernel_size=2, stride=2)
        self.dem_head = nn.Conv2d(skip_channels // 4, 1, kernel_size=1)

        # Mask branch 
        self.up4_mask = nn.ConvTranspose2d(skip_channels // 2 + skip_channels, skip_channels // 4, kernel_size=2, stride=2)
        self.mask_head = nn.Conv2d(skip_channels // 4, 1, kernel_size=1)

    def forward(self, x, skips):
        c2, c3, c4, c5 = skips
        B = x.size(0)

        # Shared upsampling
        x = self.fc(x).view(B, c5.size(1), 8, 8)  
        x = F.relu(self.up1(x))                   
        x = F.interpolate(x, size=c4.shape[-2:], mode='nearest')
        x = torch.cat([x, c4], dim=1)            
        x = F.relu(self.up2(x))                  
        x = F.interpolate(x, size=c3.shape[-2:], mode='nearest')
        x = torch.cat([x, c3], dim=1)           
        x = F.relu(self.up3(x))                 

        # DEM branch
        dem_x = F.interpolate(x, size=c2.shape[-2:], mode='nearest')
        dem_x = torch.cat([dem_x, c2], dim=1)    
        dem_x = F.relu(self.up4_dem(dem_x))    
        dem = self.dem_head(F.interpolate(dem_x, scale_factor=2, mode='nearest')).squeeze(1)  # (B, 256, 256)

        # Mask branch (logits output)
        mask_x = F.interpolate(x, size=c2.shape[-2:], mode='nearest')
        mask_x = torch.cat([mask_x, c2], dim=1)  
        mask_x = F.relu(self.up4_mask(mask_x))    
        mask = self.mask_head(F.interpolate(mask_x, scale_factor=2, mode='nearest')).squeeze(1)  # (B, 256, 256)

        return dem, mask  

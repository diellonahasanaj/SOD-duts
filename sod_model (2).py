import torch
import torch.nn as nn

class SODModel(nn.Module):
    def __init__(self):
            super(SODModel, self).__init__()
            
            self.enc1 = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2) 
            )
            self.enc2 = nn.Sequential(
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2) 
            )
            self.enc3 = nn.Sequential(
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2) 
            )

            self.dec1 = nn.Sequential(
                nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2), # 28 -> 56
                nn.ReLU()
            )
            self.dec2 = nn.Sequential(
                nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2), # 56 -> 112
                nn.ReLU()
            )
            self.dec3 = nn.Sequential(
                nn.ConvTranspose2d(64, 1, kernel_size=2, stride=2), # 112 -> 224
                nn.Sigmoid() 
            )

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)
        
        d1 = self.dec1(x3)
        d2 = self.dec2(d1)
        out = self.dec3(d2)
        return out
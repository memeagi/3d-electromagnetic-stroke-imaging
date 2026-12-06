import torch
from torch import nn

def block(a,b):
    return nn.Sequential(nn.Conv3d(a,b,3,padding=1),nn.ReLU(),nn.Conv3d(b,b,3,padding=1),nn.ReLU())

class UNet3D(nn.Module):
    def __init__(self, channels=2, base=16):
        super().__init__()
        self.enc=nn.ModuleList([block(channels,base),block(base,base*2),block(base*2,base*4)])
        self.pool=nn.MaxPool3d(2)
        self.mid=block(base*4,base*8)
        self.up=nn.ModuleList([nn.ConvTranspose3d(base*8,base*4,2,2),nn.ConvTranspose3d(base*4,base*2,2,2),nn.ConvTranspose3d(base*2,base,2,2)])
        self.dec=nn.ModuleList([block(base*8,base*4),block(base*4,base*2),block(base*2,base)])
        self.out=nn.Conv3d(base,1,1)
    def forward(self,x):
        skips=[]
        for layer in self.enc:
            x=layer(x); skips.append(x); x=self.pool(x)
        x=self.mid(x)
        for up,dec,s in zip(self.up,self.dec,reversed(skips)):
            x=dec(torch.cat([up(x),s],dim=1))
        return self.out(x)

class Classifier3D(nn.Module):
    def __init__(self,channels=2):
        super().__init__()
        self.net=nn.Sequential(block(channels,16),nn.MaxPool3d(2),block(16,32),nn.MaxPool3d(2),block(32,64),nn.AdaptiveAvgPool3d(1),nn.Flatten(),nn.Dropout(.3),nn.Linear(64,3))
    def forward(self,x): return self.net(x)

def segmentation_loss(logits,y):
    p=logits.sigmoid(); dims=(1,2,3,4)
    dice=(2*(p*y).sum(dims)+1e-6)/(p.sum(dims)+y.sum(dims)+1e-6)
    return nn.functional.binary_cross_entropy_with_logits(logits,y)+1-dice.mean()

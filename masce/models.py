"""Optional PyTorch reference submodules, NOT recovered study checkpoints.

Dimensions not given in the manuscript are implementation choices. The detector
head requires a separately specified target assignment/loss and decoding recipe.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_small

class Detector(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.backbone=mobilenet_v3_small(weights=None).features
        self.head=nn.Sequential(nn.Conv2d(576,128,3,padding=1),nn.ReLU())
        self.classification=nn.Conv2d(128,classes,1)
        self.box=nn.Conv2d(128,4,1)
    def forward(self,x):
        z=self.head(self.backbone(x))
        return self.classification(z),F.softplus(self.box(z))

class OCR(nn.Module):
    def __init__(self,vocabulary_size):
        super().__init__()
        self.localize=nn.Sequential(nn.Conv2d(1,16,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d((4,8)),nn.Flatten(),nn.Linear(512,6))
        nn.init.zeros_(self.localize[-1].weight)
        with torch.no_grad(): self.localize[-1].bias.copy_(torch.tensor([1.,0.,0.,0.,1.,0.]))
        layers=[]; prev=1
        for c in (32,64,128,256):
            layers.extend([nn.Conv2d(prev,c,3,padding=1),nn.BatchNorm2d(c),nn.ReLU(),nn.MaxPool2d((2,1))]);prev=c
        self.cnn=nn.Sequential(*layers)
        self.rnn=nn.LSTM(256,128,bidirectional=True,batch_first=True)
        self.classify=nn.Linear(256,vocabulary_size+1)
    def forward(self,x,rectify=True):
        if rectify:
            theta=self.localize(x).reshape(-1,2,3)
            x=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),align_corners=False)
        x=self.cnn(x).mean(dim=2).transpose(1,2)
        x,_=self.rnn(x)
        return self.classify(x).log_softmax(-1).transpose(0,1)

class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.speech=nn.Linear(768,512)
        self.vision=nn.Linear(512,512)
        self.text=nn.Linear(512,512)
        self.attention=nn.MultiheadAttention(512,8,dropout=.1,batch_first=True)
        self.norm=nn.LayerNorm(512)
    def forward(self,speech,vision,text):
        q=self.speech(speech); memory=torch.cat([self.vision(vision),self.text(text)],dim=1)
        z,_=self.attention(q,memory,memory,need_weights=False)
        return self.norm(q+z)

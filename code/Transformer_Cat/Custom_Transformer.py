import timm
import torch
import torch.nn as nn
from Strato_Filters_Application_Input import MRMFFeatureExtractor

class CustomTransformer(nn.Module):
    def __init__(self, num_classes):
        super(CustomTransformer, self).__init__()
        #definizione del backbone di base da utilizzare(transformer swin pre-addestrato su Image-Net)
        #utilizzato per il modulo di attenzione acustica ( dato che è già addestrato su immagini)
        self.backbone = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True)

        # aggiunta del modulo per l'estrazione delle caratteristiche MRMF
        self.mrmf = MRMFFeatureExtractor(sample_rate=32000, embed_dim=768, window_size=[512,1024,2048], n_mels=128)
        self.backbone.add_module('mrmf', self.mrmf)

        #rimozione modulo classificatore del backbone
        self.backbone.head = nn.Identity()
        self.classifier = nn.Linear(768, num_classes)


    
    
    def forward(self, x):
        #estrazione delle caratteristiche con il backbone e il modulo MRMF
        features = self.backbone.mrmf(x)

        

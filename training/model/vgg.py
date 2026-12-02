import torch
from torch import nn
from torchvision import models


class VGGPerceptualLoss(nn.Module):
    """VGG19 feature L1 and Gram-matrix MSE against gt at the given layer ends.

    Inputs are fed as they come (BGR in [0, 1], no ImageNet normalisation), as in the author's
    training code. The ImageNet weights come from torchvision (TORCH_HOME cache).
    """

    def __init__(
        self, indices=(2, 7, 12, 21, 30), weights=(1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4, 1.0)
    ):
        super().__init__()
        self.indices = list(indices)
        self.layer_weights = list(weights)
        self.vgg_pretrained_features = models.vgg19(
            weights=models.VGG19_Weights.IMAGENET1K_V1
        ).features
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, X, Y):
        k = 0
        loss0 = 0
        loss1 = 0
        for i in range(self.indices[-1]):
            X = self.vgg_pretrained_features[i](X)
            Y = self.vgg_pretrained_features[i](Y)
            if (i + 1) in self.indices:
                n, c, h, w = X.shape
                pX = X.reshape(n, c, h * w)
                pY = Y.reshape(n, c, h * w)
                gX = torch.matmul(pX, pX.transpose(-2, -1)) / (h * w)
                gY = torch.matmul(pY, pY.transpose(-2, -1)) / (h * w)
                loss0 += self.layer_weights[k] * (X - Y.detach()).abs().mean()
                loss1 += self.layer_weights[k] * ((gX - gY.detach()) ** 2).mean()
                k += 1
        return loss0, loss1

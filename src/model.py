import torch
import torch.nn as nn
import torch.nn.functional as F

import lightning as L
from torchmetrics.classification import MulticlassAccuracy
from torchvision.models import resnet18, ResNet18_Weights


class LitResNetClassifier(L.LightningModule):
    def __init__(self, num_classes: int = 5, lr: float = 1e-3, freeze_backbone: bool = False):
        super().__init__()
        self.save_hyperparameters()

        # 1) Pretrained ResNet18 backbone
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT)

        # 2) Replace final fully connected layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

        # 3) Optionally freeze backbone
        if freeze_backbone:
            for name, param in self.backbone.named_parameters():
                if not name.startswith("fc."):
                    param.requires_grad = False

        # metrics
        self.train_acc = MulticlassAccuracy(num_classes=num_classes)
        self.val_acc = MulticlassAccuracy(num_classes=num_classes)

    def forward(self, x):
        return self.backbone(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)

        preds = torch.argmax(logits, dim=1)
        acc = self.train_acc(preds, y)

        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train_acc", acc, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits, y)

        preds = torch.argmax(logits, dim=1)
        acc = self.val_acc(preds, y)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_acc", acc, on_step=False, on_epoch=True, prog_bar=True)

    def configure_optimizers(self):
        # NOTE: no scheduler here, just Adam
        optimizer = torch.optim.Adam(self.parameters(), lr=self.hparams.lr)
        return optimizer

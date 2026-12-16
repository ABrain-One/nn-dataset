import torch
import torch.nn as nn
import numpy as np
import gc
import torchvision
from torch.amp import autocast, GradScaler

def supported_hyperparameters():
    return {'lr', 'dropout', 'momentum'}

def autocast_ctx(enabled=True):
    return autocast("cuda", enabled=enabled)

def make_scaler(enabled=True):
    return GradScaler("cuda", enabled=enabled)

class _MobileNetV2(nn.Module):
    def __init__(self, in_ch=3):
        super().__init__()
        if hasattr(torchvision.models, "get_model"):
            self.m = torchvision.models.get_model("mobilenet_v2", weights="DEFAULT")
        else:
            self.m = torchvision.models.mobilenet_v2(pretrained=True)
        
        # Extract features (everything before the final classifier Linear)
        children = list(self.m.children())
        self.features = nn.Sequential(*children[:-1])
        self.adapt = nn.Conv2d(in_ch, 3, 1) if in_ch != 3 else nn.Identity()
        self._dim = None

    def _probe(self, x):
        if self._dim is None:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224, device=x.device)
                out = self.features(self.adapt(dummy))
                out = nn.functional.adaptive_avg_pool2d(out, 1).flatten(1)
                self._dim = out.shape[1]
        return self._dim

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(-1).unsqueeze(-1)
        x = self.adapt(x)
        y = self.features(x)
        y = nn.functional.adaptive_avg_pool2d(y, 1).flatten(1)
        return y

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.use_amp = prm.get("use_amp", False)
        drop = float(prm.get("dropout", 0.1))

        # MobileNetV2 Backbone (~2.2M params)
        self.backbone = _MobileNetV2(in_ch=3).to(device)
        self.dim = self.backbone._probe(torch.zeros(1, 3, 224, 224, device=device))

        # Fusion Classifier
        self.classifier = nn.Sequential(
            nn.Linear(self.dim, 512),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(512, out_shape[0])
        )
        
        self._scaler = make_scaler(enabled=self.use_amp)

    def forward(self, x):
        x = x.to(self.device)
        f = self.backbone(x)
        return self.classifier(f)

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum']
        )
        self._scaler = make_scaler(enabled=self.use_amp)

    def learn(self, train_data):
        self.train()
        scaler = self._scaler
        train_iter = iter(train_data)
        try:
            for batch_idx, (inputs, labels) in enumerate(train_iter):
                inputs = inputs.to(self.device).float()
                labels = labels.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)

                with autocast_ctx(enabled=self.use_amp):
                    outputs = self(inputs)
                    loss = self.criterion(outputs, labels)

                if not torch.isfinite(loss):
                    continue

                if self.use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.parameters(), 3.0)
                    scaler.step(self.optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.parameters(), 3.0)
                    self.optimizer.step()
        finally:
            if hasattr(train_iter, 'shutdown'):
                train_iter.shutdown()
            del train_iter
            gc.collect()
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(64)
        )
        self.features = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten()
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)
        self.to_device(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        params = [{'params': self.features.parameters()},
                  {'params': self.classifier.parameters(), 'lr': prm.get('lr_head', prm['lr'])}]
        self.optimizer = torch.optim.SGD(
            params,
            lr=prm['lr'],
            momentum=prm['momentum']
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def to_device(self, prm):
        weight_decay = prm.get('weight_decay', 0)
        if weight_decay > 0:
            decay_params = []
            no_decay_params = []
            for name, param in self.features.named_parameters():
                if not param.requires_grad:
                    continue  # frozen weights
                if '.bn.' in name:
                    no_decay_params.append(param)
                else:
                    decay_params.append(param)
            self.optimizer = torch.optim.SGD(
                [
                    {'params': no_decay_params, 'weight_decay': 0},
                    {'params': decay_params},
                    {'params': self.classifier.parameters(), 'lr': prm.get('lr_head', prm['lr']), 'weight_decay': 0}
                ],
                lr=prm['lr'],
                momentum=prm['momentum']
            )

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}
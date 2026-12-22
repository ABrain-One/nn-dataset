import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.layer = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False)
        )

    def forward(self, x):
        return x + self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            Block(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            Block(64),
            Block(64),
            nn.AdaptiveAvgPool2d(6),
        )
        self.classifier = nn.Linear(6 * 6 * 64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0
        )

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}
    def supported_hyperparameters(self):
        return {'lr', 'momentum'}
    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

class Block_Attn(Block):
    def __init__(self, in_channels):
        super().__init__(in_channels)
        self.attn = nn.MultiheadAttention(in_channels, 1, batch_first=True)

    def forward(self, x):
        x = super().forward(x)
        return self.attn(x, x, x)[0]

class Attn_Layer(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.attn = nn.MultiheadAttention(in_channels, 1, batch_first=True)

    def forward(self, x):
        return self.attn(x, x, x)[0]

class Attention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.attn = nn.MultiheadAttention(in_channels, 1, batch_first=True)

    def forward(self, x):
        return self.attn(x, x, x)[0]

class Attention_Layer(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.attn = nn.MultiheadAttention(in_channels, 1, batch_first=True)

    def forward(self, x):
        return self.attn(x, x, x)[0]

class Attn_Block(Block):
    def __init__(self, in_channels):
        super().__init__(in_channels)
        self.attn = nn.MultiheadAttention(in_channels, 1, batch_first=True)

    def forward(self, x):
        x = super().forward(x)
        return self.attn(x, x, x)[0]

def supported_hyperparameters():
    return {'lr', 'momentum'}
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4, dropout=0.):
        super().__init__()
        hidden_dim = int(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            # bottleneck
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # bottleneck
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.Dropout(dropout),
            nn.ReLU6(inplace=True),
            # bottleneck
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expand_ratio=4, dropout=0.2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1, expand_ratio=4, dropout=0.2),
            Block(64, 64, stride=2, expand_ratio=4, dropout=0.2),
            Block(64, 128, stride=1, expand_ratio=4, dropout=0.2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 128, stride=1, expand_ratio=4, dropout=0.2)
        )
        self.classifier = nn.Linear(128, num_classes)
        self._create_hyperparams(prm)

    def _create_hyperparams(self, prm):
        lr = prm['lr'] if 'lr' in prm else 0.01
        momentum = prm['momentum'] if 'momentum' in prm else 0.9
        weight_decay = prm.get('weight_decay', 0.)
        self.learning_rate = lr
        self.momentum = momentum
        self.weight_decay = weight_decay

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
        return self.classifier(x)

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters())
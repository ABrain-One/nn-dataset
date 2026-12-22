import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, norm_layer=nn.BatchNorm2d):
        super(Block, self).__init__()
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels
        layers = []
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False))
            layers.append(norm_layer(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, bias=False),
            norm_layer(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            norm_layer(out_channels)
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.block(x) if self.use_res_connect else self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        stem_channels = 32
        self.stem = nn.Conv2d(in_channels, stem_channels, kernel_size=3, stride=2, padding=1)
        self.norm = nn.BatchNorm2d(stem_channels)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.featuremap_size = (16, 16)
        series = [
            Block(stem_channels, 16, stride=1, expand_ratio=1),
            Block(16, 24, stride=2, expand_ratio=4),
            Block(24, 40, stride=2, expand_ratio=3),
            Block(40, 80, stride=2, expand_ratio=3),
            Block(80, 96, stride=1, expand_ratio=6),
            Block(96, 112, stride=1, expand_ratio=3),
            Block(112, 192, stride=2, expand_ratio=3),
            Block(192, 320, stride=1, expand_ratio=6)
        ]
        self.series = nn.Sequential(*series)
        self.classifier = nn.Linear(320, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.pool(x)
        x = self.series(x)
        x = nn.functional.adaptive_avg_pool2d(x, 1)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()
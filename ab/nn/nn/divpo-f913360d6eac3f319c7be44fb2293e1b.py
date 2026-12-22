import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = int(round(in_channels * expand_ratio))
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
            ])
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        self.block1 = InvertedResidual(32, 32, stride=1, expand_ratio=1)
        self.block2 = InvertedResidual(32, 32, stride=1, expand_ratio=2)
        self.block3 = InvertedResidual(32, 32, stride=1, expand_ratio=2)
        self.block4 = InvertedResidual(32, 32, stride=1, expand_ratio=2)
        self.block5 = InvertedResidual(32, 32, stride=1, expand_ratio=2)
        self.block6 = InvertedResidual(32, 32, stride=1, expand_ratio=2)
        self.block7 = InvertedResidual(32, 32, stride=1, expand_ratio=2)
        self.block8 = InvertedResidual(32, 32, stride=1, expand_ratio=2)
        self.block9 = InvertedResidual(32, 32, stride=1, expand_ratio=2)
        self.block10 = InvertedResidual(32, 32, stride=1, expand_ratio=2)
        self.block11 = InvertedResidual(32, 64, stride=2, expand_ratio=2)
        self.block12 = InvertedResidual(64, 64, stride=1, expand_ratio=2)
        self.block13 = InvertedResidual(64, 64, stride=1, expand_ratio=2)
        self.block14 = InvertedResidual(64, 64, stride=1, expand_ratio=2)
        self.block15 = InvertedResidual(64, 64, stride=1, expand_ratio=2)
        self.block16 = InvertedResidual(64, 64, stride=1, expand_ratio=2)
        self.block17 = InvertedResidual(64, 64, stride=1, expand_ratio=2)
        self.block18 = InvertedResidual(64, 64, stride=1, expand_ratio=2)
        self.block19 = InvertedResidual(64, 64, stride=1, expand_ratio=2)
        self.block20 = InvertedResidual(64, 64, stride=1, expand_ratio=2)
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        x = self.block12(x)
        x = self.block13(x)
        x = self.block14(x)
        x = self.block15(x)
        x = self.block16(x)
        x = self.block17(x)
        x = self.block18(x)
        x = self.block19(x)
        x = self.block20(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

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
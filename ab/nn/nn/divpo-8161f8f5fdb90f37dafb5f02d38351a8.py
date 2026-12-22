import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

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
            Block(32, 32, 1),
            Block(32, 64, 2),
            Block(64, 128, 2),
            Block(128, 256, 2),
            Block(256, 64, 1),
            Block(64, 32, 1)
        )
        self.classifier = nn.Linear(32 * 8 * 8, num_classes)
        self._init_weights()
        self.to(device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'])

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (8, 8))
        x = x.permute(0, 2, 3, 1).flatten(1, 3)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'],
            momentum=prm['momentum']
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

# Edge-friendly hyperparameters:
# [16, 64, 128, 64, 32] <= 1024 (reduce by 16, 64, 128, 64, 32 channels)
# [32, 64, 128, 256, 64] <= 1024 (reduce by 32, 64, 128, 256, 64 channels)
# [16, 64, 128, 256, 32] <= 1024 (reduce by 16, 64, 128, 256, 32 channels)
# [32, 64, 128, 256, 128] <= 1024 (reduce by 32, 64, 128, 256, 128 channels)
# [16, 64, 128, 256, 128] <= 1024 (reduce by 16, 64, 128, 256, 128 channels)
# [32, 64, 128, 512, 64] <= 1024 (reduce by 32, 64, 128, 512, 64 channels)
# [16, 64, 128, 512, 64] <= 1024 (reduce by 16, 64, 128, 512, 64 channels)
# [32, 64, 256, 512, 128] <= 1024 (reduce by 32, 64, 256, 512, 128 channels)
# [16, 64, 256, 512, 128] <= 1024 (reduce by 16, 64, 256, 512, 128 channels)
# [32, 64, 256, 1024, 64] <= 1024 (reduce by 32, 64, 256, 1024, 64 channels)
# [16, 64, 256, 1024, 64] <= 1024 (reduce by 16, 64, 256, 1024, 64 channels)
# [32, 64, 256, 1024, 128] <= 1024 (reduce by 32, 64, 256, 1024, 128 channels)
# [16, 64, 256, 1024, 128] <= 1024 (reduce by 16, 64, 256, 1024, 128 channels)
# [32, 128, 256, 512, 128] <= 1024 (reduce by 32, 128, 256, 512, 128 channels)
# [16, 128, 256, 512, 128] <= 1024 (reduce by 16, 128, 256, 512, 128 channels)
# [32, 128, 256, 1024, 128] <= 1024 (reduce by 32, 128, 256, 1024, 128 channels)
# [16, 128, 256, 1024, 128] <= 1024 (reduce by 16, 128, 256, 1024, 128 channels)
# [32, 128, 256, 1024, 256] <= 1024 (reduce by 32, 128, 256, 1024, 256 channels)
# [16, 128, 256, 1024, 256] <= 1024 (reduce by 16, 128,
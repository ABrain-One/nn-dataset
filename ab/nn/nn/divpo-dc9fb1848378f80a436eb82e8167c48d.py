import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(32)
        )

        self.stage1 = self._make_stage(32, 64, 3, 1, 1)
        self.stage2 = self._make_stage(64, 128, 4, 2, 1)
        self.stage3 = self._make_stage(128, 256, 6, 2, 1)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, self.num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_stage(self, in_channels, out_channels, block_num, stride, pad):
        stage = []
        step = 0
        if stride != 1 or in_channels != out_channels:
            step += 1
        if step > 0:
            stage.append(nn.Conv2d(in_channels, out_channels, kernel_size=3,
                                   stride=stride, padding=pad, bias=False))
            stage.append(nn.BatchNorm2d(out_channels))
        for _ in range(block_num):
            stage.append(nn.Conv2d(out_channels, out_channels, kernel_size=3,
                                   stride=1, padding=pad, bias=False))
            stage.append(nn.BatchNorm2d(out_channels))
            stage.append(nn.ReLU(inplace=True))
        return nn.Sequential(*stage)

    def forward(self, x):
        x = self.features(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def learn(self, train_data):
        self.train()
        running_loss = 0.0
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item()
        return running_loss / len(train_data)
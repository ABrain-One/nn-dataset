import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(2, 2)
        )
        self.block1 = Block(32, 32, kernel_size=3, stride=1, padding=1)
        self.block2 = Block(32, 64, kernel_size=5, stride=2, padding=2)
        self.block3 = Block(64, 64, kernel_size=3, stride=1, padding=1)
        self.block4 = Block(64, 128, kernel_size=5, stride=2, padding=2)
        self.block5 = Block(128, 128, kernel_size=3, stride=1, padding=1)
        self.block6_last_dim = 128
        self.block6_num_units = 2
        self.block6_unit_size = 128
        self.block6 = self._make_block(self.block6_last_dim, self.block6_num_units, self.block6_unit_size)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.block6_unit_size, num_classes)

        m_name = "block6"
        if len(prm) > 0:
            for n, v in prm.items():
                if n.startswith(m_name):
                    self.__dict__[n] = v
        for m in self.children():
            if m is not self.block6 and isinstance(m, nn.BatchNorm2d):
                m.eps = 1e-04
                m.momentum = 0.025

        for m in self.children():
            if isinstance(m, Block):
                continue
            if isinstance(m, nn.BatchNorm2d):
                m.eps = 1e-04
                m.momentum = 0.025
            elif isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight, 0, 0.01)
                m.bias.data.fill_(0.0)

        for m in self.block6:
            if isinstance(m, nn.BatchNorm2d):
                m.eps = 1e-04
                m.momentum = 0.025
            elif isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight, 0, 0.01)
                m.bias.data.fill_(0.0)

        for m in self.children():
            if m is self.block6:
                continue
            for p in m.parameters():
                p.requires_grad_()

    def _make_block(self, input_channels, num_blocks, output_channels):
        layers = []
        for _ in range(num_blocks):
            layers += [
                Block(input_channels, output_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
            ]
            input_channels = output_channels
        return nn.Sequential(*layers)

    def learn_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.learn_setup(prm)

    def learn_data(self):
        for _ in range(450):
            for _ in range(1, 4):
                self.learn([(torch.randn(4, 3, 32, 32), torch.randint(0, 100, (450,)))])
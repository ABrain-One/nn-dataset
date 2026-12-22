import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 2, stride=1)
        self.layer2 = self._make_layer(32, 64, 2, stride=2)
        self.layer3 = self._make_layer(64, 128, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, out_shape[0])
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.001)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_pipeline(net, prm):
    net.train_setup(prm)
    optimizer = net.optimizer
    criterion = net.criteria[0]
    for inputs, labels in train_data:
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
    return net

def get_model_complexity_info(net, in_shape, dataset, device):
    net.to(device)
    dummy_input = torch.randn(in_shape, device=device)
    total_params = sum(p.numel() for p in net.parameters())
    macs, params = profile(net, inputs=(dummy_input,), verbose=False)
    return {'params': total_params, 'flops': macs}

def profile(net, inputs, verbose=False):
    net.eval()
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
    inputs = tuple(inputs)
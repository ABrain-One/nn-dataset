import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.ReLU(inplace=True)
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        self.layer = nn.Sequential(*layers)

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(64, 64)
        self.layer2 = Block(64, 128, stride=2)
        self.layer3 = Block(128, 256, stride=2)
        self.layer4 = Block(256, 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        in_channels = 512 * 6 * 6
        num_classes = int(out_shape[0])
        self.classifier = nn.Linear(in_channels, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __next_block_size(self, in_channels):
        for size in [64, 128, 256, 512]:
            if in_channels <= size:
                return size
        return 512

    def __create_block(self, idx, in_channels):
        block_size = self.__next_block_size(in_channels)
        return Block(in_channels, block_size)

    def __create_body(self):
        layers = []
        in_channels = 64
        layers += [self.__create_block(1, in_channels)]
        for i in range(2, 5):
            layers += [self.__create_block(i, in_channels)]
            in_channels = layers[-1].layer[-1].out_channels
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        return nn.Sequential(*layers)

    def __repr__(self):
        return "Simple yet powerful architecture, crafted for speed and efficiency."

def check_trace(m, x, training):
    x = x.view(-1, 3, 32, 32)
    if training:
        m.train()
    with torch.no_grad():
        return m(x)

def create_model(in_shape, out_shape, prm):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Net(in_shape, out_shape, prm, device)
    assert isinstance(model, nn.Module)
    assert len(in_shape) == 4
    in_channels = in_shape[1]
    assert 3 <= in_channels <= 3
    assert isinstance(out_shape, torch.Tensor)
    assert out_shape.dim() == 1
    assert out_shape.numel() == 100
    model._trace = lambda: check_trace(model, torch.zeros(1, in_channels, 32, 32), False)
    return model
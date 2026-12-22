import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 64, kernel_size=3, padding=1, stride=1)
        self.layer2 = Block(64, 128, kernel_size=3, padding=1, stride=2)
        self.layer3 = nn.Sequential(
            Block(128, 256, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer4 = Block(256, 512, kernel_size=3, padding=1, stride=1)
        self.layer5 = nn.Sequential(
            Block(512, 512, kernel_size=3, padding=1, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return super().__repr__() + f'(stem={self.stem}, layer1={self.layer1}, layer2={self.layer2}, layer3={self.layer3}, layer4={self.layer4}, layer5={self.layer5}, classifier={self.classifier})'

def check_trace(m):
    return isinstance(m, (nn.BatchNorm2d, Block)) and not isinstance(m, nn.ReLU)

def trace_model(m, inputs):
    if isinstance(m, Block):
        if m.block[1] is not None:
            inputs = m.block(inputs)
        return m.block[-1](inputs)
    elif isinstance(m, nn.BatchNorm2d):
        return m(inputs)
    return inputs

def create_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    inputs = torch.empty(1, *in_shape)
    trace_fn = partial(trace_model, inputs=inputs)
    model._slow_paths = check_trace
    model._trace_forward = partial(torch.jit.trace, model, inputs, check_trace=check_trace)
    return model
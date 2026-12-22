import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def is_2d_tensor(value):
    return isinstance(value, torch.Tensor) and len(value.shape) == 2

class ConvBnAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1, norm_layer=nn.BatchNorm2d, act_layer=nn.ReLU):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=False)
        self.bn = norm_layer(out_channels)
        self.act = act_layer(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            ConvBnAct(64, 128, kernel_size=3, stride=1, padding=1, norm_layer=nn.BatchNorm2d, act_layer=nn.ReLU),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(ConvBnAct, 128, 128, 3, 1, 1, 1)
        self.layer2 = self.make_layer(ConvBnAct, 128, 256, 3, 2, 1, 2)
        self.layer3 = self.make_layer(ConvBnAct, 256, 256, 3, 1, 1, 1)
        self.layer4 = self.make_layer(ConvBnAct, 256, 512, 3, 2, 1, 2)
        self.layer5 = self.make_layer(ConvBnAct, 512, 512, 3, 1, 1, 1)
        self.layer6 = self.make_layer(ConvBnAct, 512, 1024, 3, 2, 1, 2)
        self.layer7 = self.make_layer(ConvBnAct, 1024, 1024, 3, 1, 1, 1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(1024 * 6 * 6, num_classes)
        self.dropout = nn.Dropout(p=0.3)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.to(device)
        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def make_layer(self, block, in_channels, out_channels, kernel_size, stride, padding, groups):
        layers = []
        layers.append(block(in_channels, out_channels, kernel_size, stride, padding, groups))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net (params: {sum(p.numel() for p in self.parameters() if p.requires_grad):d}, layers: {[int(v) for k, v in self.__dict__.items() if k.isdigit()]})'

    def __len__(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __add__(self, other):
        if not isinstance(other, nn.Module):
            raise TypeError(f'Addition operation between Net and {type(other)} is not supported.')
        return nn.Sequential(self, other)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, other):
        if isinstance(other, (int, float)):
            return nn.Sequential(*[self[i] for i in range(len(self)) for _ in range(other)])
        raise TypeError(f'Multiplication operation between Net and {type(other)} is not supported.')

    def __rmul__(self, other):
        return self.__mul__(other)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return nn.Sequential(*[self.stem[i] for i in range(idx.start, idx.stop, idx.step) if i is not None])
        return self.stem[idx]

    def __iter__(self):
        for layer in self.stem:
            yield layer

    def __len__(self):
        return len(self.stem)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_parameters'] = {k: v.cpu() for k, v in state['_parameters'].items()}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._parameters = {k: v.to(self.device) for k, v in self._parameters.items()}
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(blocks - 1):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def get_workspace_size(m, input_size):
    input = torch.empty(*input_size, dtype=torch.float32, device='cuda')
    return torch.cuda.memory_reserved(m.device) - torch.cuda.memory_allocated(m.device) + torch.cuda.memory_allocated(m.device)

def train_setup(m, prm):
    m.train_setup(prm)
    m.to('cuda')

def learn(m, train_data):
    learn.net = m
    train_setup(m, {'lr': 0.01, 'momentum': 0.9})
    m.learn(train_data)
    learn.net = None

def get_model(in_shape, out_shape, prm):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Net(in_shape, out_shape, prm, device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params <= 500000, f'Total parameters {total_params} exceed the limit of 500000'
    return model

def check_shape(shape):
    assert isinstance(shape, tuple) and len(shape) == 4, 'Input shape must be a 4D tuple (batch, channels, height, width)'
    assert shape[1] in {1, 3}, 'Channels must be 1 or 3'

def export_model(model):
    return model.state_dict()

def train_loop(model, train_data):
    learn.net = model
    train_setup(model, {'lr': 0.01, 'momentum': 0.9})
    for inputs, labels in train_data:
        inputs = inputs.to('cuda')
        labels = labels.to('cuda')
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        model.optimizer.step()

class TestTrainer(object):
    def __init__(self, model):
        self.model = model

    def train_setup(self, prm):
        self.model.train_setup(prm)

    def learn(self, train_data):
        train_loop(self.model, train_data)
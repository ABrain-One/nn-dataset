import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 64, kernel_size=3, padding=1, bias=False)
        self.batchnorm1 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoder1 = self._make_layer(64, 64, stride=1, num_blocks=2)
        self.encoder2 = self._make_layer(64, 128, stride=2, num_blocks=2)
        self.encoder3 = self._make_layer(128, 256, stride=2, num_blocks=2)
        self.encoder4 = self._make_layer(256, 512, stride=2, num_blocks=2)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)

    def _make_layer(self, in_channels, out_channels, stride, num_blocks):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, num_blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.pool(torch.relu(x))

        x = self.encoder1(x)
        x = self.encoder2(x)
        x = self.encoder3(x)
        x = self.encoder4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.batchnorm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.batchnorm(x)
        x = self.relu(x)
        return x

def check_shape(prm):
    return 'in_shape' in prm and isinstance(prm['in_shape'], (list, tuple)) and len(prm['in_shape']) in [3, 4]

def validate_prm(prm):
    if not prm: return {'lr': 0.01, 'momentum': 0.9}
    if 'lr' not in prm or 'momentum' not in prm:
        prm['lr'], prm['momentum'] = 0.01, 0.9
    return prm

def supported_hyperparameters():
    return {'lr', 'momentum'}

def load_pretrained(self):
    pass

def build_model(prm):
    prm = validate_prm(prm)
    args = dict(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    model = Net(**args)
    model.learn = lambda *args: None
    model.load_state_dict({n.replace('module.', ''): p for n, p in model.state_dict().items()})
    return model
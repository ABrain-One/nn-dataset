import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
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
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32)
        self.layer2 = Block(32, 64, kernel_size=3, stride=2)
        self.layer3 = nn.Sequential(
            Block(64, 64),
            Block(64, 128, kernel_size=3, stride=2)
        )
        self.layer4 = nn.Sequential(
            Block(128, 128),
            Block(128, 256, kernel_size=3, stride=2)
        )
        self.layer5 = nn.Sequential(
            Block(256, 256),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)
        
        self._set_dropout(prm.get('dropout', 0.0))

    def _set_dropout(self, dropout):
        if dropout > 0:
            self.dropout = nn.Dropout(p=dropout)
        else:
            self.dropout = None

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = x.view(x.size(0), -1)
        if self.dropout is not None:
            x = self.dropout(x)
        return self.classifier(x)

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __repr__(self):
        return "Net(dropout=%r)" % getattr(self, "dropout", None)

def check_shape(shape):
    assert len(shape) == 4, 'Expected (N, C, H, W) or (C, H, W), got: %s' % shape
    assert shape[1] in {1, 3}, 'Expected 1 or 3 channels, got: %s' % shape[1]

def validate_prm(prm):
    assert 'lr' in prm, 'Missing mandatory hyperparam: lr'
    assert 'momentum' in prm, 'Missing mandatory hyperparam: momentum'

def load_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    validate_prm(prm)
    class Net(nn.Module):
        def __init__(self, in_shape, out_shape, prm, device):
            super(Net, self).__init__()
            self.device = device
            self.features = nn.Sequential(
                nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                Block(32, 32),
                Block(32, 64, stride=2),
                Block(64, 64),
                Block(64, 128, stride=2),
                Block(128, 128),
                Block(128, 256, stride=2),
                Block(256, 256),
                nn.AdaptiveAvgPool2d((6, 6))
            )
            self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])

            self._set_dropout(prm.get('dropout', 0.0))

        def _set_dropout(self, dropout):
            if dropout > 0:
                self.dropout = nn.Dropout(p=dropout)
            else:
                self.dropout = None

        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            if self.dropout is not None:
                x = self.dropout(x)
            return self.classifier(x)

        def train_setup(self, prm):
            self.to(self.device)
            self.criteria = (nn.CrossEntropyLoss().to(self.device),)
            self.optimizer = torch.optim.SGD(
                self.parameters(),
                lr=prm['lr'],
                momentum=prm['momentum'],
            )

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

    model = Net(in_shape, out_shape, prm, device='cpu')
    weight_count = sum(p.numel() for p in model.parameters())
    assert weight_count <= 500000, 'The total number of weights must be less or equal to 500000, but got: %d' % weight_count
    return model
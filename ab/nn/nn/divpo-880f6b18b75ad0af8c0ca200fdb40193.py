import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        x = self.pool(x)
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
            weight_decay=prm.get('weight_decay', 0.0005)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self):
        return f'{self.__class__.__name__}(params={self.count_parameters():d})'

def check_train_setup(net, prm):
    # Check for required output
    x = torch.zeros((1, *net.conv1.in_features))
    y = net(x)
    assert y.shape == (1, net.classifier.out_features), y.shape

    # Setup and check loss
    net.train_setup(prm)
    x = torch.zeros((1, *net.conv1.in_features), device=next(net.parameters()).device)
    y = net(x)
    loss = net.criteria[0](y, y.new_zeros(1, dtype=torch.long))
    loss.backward()

    # Check for weight_decay (if specified)
    if 'weight_decay' in prm:
        assert 'weight_decay' in net.optimizer.param_groups[0]
        assert net.optimizer.param_groups[0]['weight_decay'] == prm['weight_decay']

def train_setup(net, prm):
    net.train_setup(prm)
    net.to(next(net.parameters()).device)

def learn(net, train_data):
    check_train_setup(net, {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005})
    net.learn(train_data)
    return net

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}
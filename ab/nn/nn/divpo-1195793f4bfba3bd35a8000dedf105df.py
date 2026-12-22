import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        self.num_classes = out_shape[0]
        self.conv1 = Block(self.in_channels, 64, stride=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block2 = self._make_layer(64, 64, stride=1)
        self.block3 = self._make_layer(64, 128, stride=2)
        self.block4 = self._make_layer(128, 256, stride=2)
        self.block5 = self._make_layer(256, 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(512 * 6 * 6, self.num_classes)

    def _make_layer(self, in_channels, out_channels, blocks=2, stride=1):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

# Hyperparameters
lr = 0.01
momentum = 0.9
weight_decay = 0.0001

# Model stub with the selected hyperparameters
def make_model():
    model = Net(
        in_shape=(3, 32, 32),
        out_shape=(10,),
        prm={'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay},
        device=torch.device('cpu')
    )
    max_params = 500000
    actual_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    while actual_params > max_params:
        for param in model.parameters():
            if param.requires_grad and param.dim() == 1:
                param.mul_(0.999)
                actual_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                break
    return model
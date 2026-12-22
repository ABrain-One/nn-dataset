import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        hidden_dim = in_channels * expansion
        self.conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(hidden_dim)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(hidden_dim, out_channels, 1, 1, 0)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.conv2(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(Block(32, 32), Block(32, 32, expansion=2))
        self.layer2 = nn.Sequential(
            nn.MaxPool2d(2, 2),
            Block(32, 64, stride=2),
            Block(64, 64, expansion=2),
        )
        self.layer3 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128, expansion=2),
            Block(128, 128, stride=2),
        )
        self.layer4 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256, expansion=2),
            Block(256, 256, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])
        self.to(device)

        self._build_optimizer(prm)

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

    def _build_optimizer(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
        )
        self.criteria = nn.CrossEntropyLoss().to(self.device)

    def train_setup(self, prm):
        self.to(self.device)
        self._build_optimizer(prm)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.forward(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return f'Net(params={500000}, layers=[' \
            'Block(32->32), Block(32->32), ' \
            'MaxPool(2)->Block(64->64), Block(64->64), ' \
            'Block(128->128), Block(128->128)->Block(128->128), ' \
            'Block(256->256), Block(256->256)->Block(256->256), ' \
            'AdaptiveAvgPool(6x6)->FC(256x36)]'

def check_shapes_equal(t1, t2):
    return t1.shape == t2.shape

def validate_shapes(in_shape, out_shape):
    expected_in_shape = torch.Size([None, 3, 32, 32])
    expected_out_shape = torch.Size([None, 100])
    return check_shapes_equal(in_shape, expected_in_shape) and check_shapes_equal(out_shape, expected_out_shape)
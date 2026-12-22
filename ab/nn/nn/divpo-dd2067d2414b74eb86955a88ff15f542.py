import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(64, 64)
        self.layer2 = Block(64, 128, stride=2)
        self.layer3 = Block(128, 256, stride=2)
        self.layer4 = Block(256, 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self.optimizer = None
        self.criteria = None

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return "Net (edge-friendly, single-pass)"

def check_shape(shape):
    assert len(shape) in (2, 3), shape
    assert shape[0] in (1, 3), shape
    assert all(map(lambda x: isinstance(x, int) and x > 0, shape)), shape

def get_equivalent_block(block):
    if isinstance(block, Block):
        return block
    assert isinstance(block, (nn.Conv2d, nn.Linear)), type(block)
    in_channels = block.in_features if isinstance(block, nn.Linear) else block.in_channels
    out_channels = block.out_features if isinstance(block, nn.Linear) else block.out_channels
    return Block(in_channels, out_channels, kernel_size=block.kernel_size, padding=block.padding, stride=block.stride)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def generate_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    assert len(out_shape) == 1 and all(map(lambda x: isinstance(x, int) and x > 0, out_shape)), out_shape
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params <= 500000, total_params
    return model
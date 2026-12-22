import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            Block(32, 32, expand_ratio=3),
            Block(32, 64, stride=2, expand_ratio=4),
            Block(64, 64, expand_ratio=3),
            Block(64, 96, stride=2, expand_ratio=4),
            Block(96, 96, expand_ratio=3),
            Block(96, 160, stride=2, expand_ratio=4),
            Block(160, 160, expand_ratio=3),
            Block(160, 240, stride=2, expand_ratio=4),
            Block(240, 240, expand_ratio=3),
            Block(240, 320, stride=2, expand_ratio=4)
        )
        self.classifier = nn.Linear(320, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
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
            self.optimizer.step()

    def __repr__(self):
        return super().__repr__() + f"(stem={self.stem}, classifier={self.classifier})"

class Block_1(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=4):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_res_connect = stride == 1 and in_channels == out_channels

        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class e_Block_1(nn.Module):
    def __init__(self, channels, out_dim, ratio, depth, pool_size, stride):
        super().__init__()
        self.depth = depth
        self.ratio = ratio
        self.channels = channels
        self.out_dim = out_dim
        self.stride = stride
        self.pool_size = pool_size
        self.block_list = self._make_layer()

    def _make_layer(self):
        layers = []
        for i in range(self.depth):
            if i == 0:
                layers.append(Block_1(self.channels, self.out_dim, self.stride, self.ratio))
            else:
                layers.append(Block_1(self.out_dim, self.out_dim, 1, self.ratio))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.block_list(x)
        x = nn.functional.adaptive_avg_pool2d(x, self.pool_size)
        return x

class edge_model(nn.Module):
    def __init__(self, in_channels, out_channels, num_classes, num_blocks, block_params):
        super().__init__()
        self.block1 = e_Block_1(in_channels, out_channels, block_params[0], num_blocks, 7, 2)
        self.block2 = e_Block_1(out_channels, out_channels, block_params[1], num_blocks, 7, 1)
        self.block3 = e_Block_1(out_channels, out_channels, block_params[2], num_blocks, 7, 1)
        self.block4 = e_Block_1(out_channels, out_channels, block_params[3], num_blocks, 7, 1)
        self.block5 = e_Block_1(out_channels, out_channels, block_params[4], num_blocks, 7, 1)
        self.classifier = nn.Linear(out_channels, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

def supported_hyperparameters():
    return ['lr', 'momentum']

def train_setup(model, prm):
    model.train()
    device = 'cpu'
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    return model, optimizer, device

def learn(model, prm, train_data):
    model.train()
    for inputs, labels in train_data:
        inputs = inputs.to(model.device)
        labels = labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss
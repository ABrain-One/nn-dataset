import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.001)
        self.momentum = prm.get('momentum', 0.9)
        self.res_depth = 26
        self.dropout = prm.get('dropout', 0.5)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.res_depth, self.num_classes)

        self.prm = prm
        self.device = device

    def build_features(self):
        layers = []
        in_channels = self.in_channels
        layers.append(
            ResBlock(in_channels, 64, stride=1)
        )
        self.res_depth = 64
        layers.append(
            nn.Dropout(p=self.dropout)
        )

        total_params = sum(p.numel() for p in self.parameters())
        assert total_params <= 500000, "Total parameters exceed limit."

        self.res_depth = 64
        return nn.Sequential(*layers)

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
        )
        self.criterion = nn.CrossEntropyLoss().to(self.device)

    def learn(self, train_data):
        self.train()
        for batch_idx, (data, target) in enumerate(train_data):
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self(data)
            loss = self.criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    def supported_hyperparameters(self):
        return ['lr', 'momentum']

    def get_lr(self):
        for param_group in self.optimizer.param_groups:
            return param_group['lr']
    def set_lr(self, lr):
        self.optimizer.param_groups[0]['lr'] = lr
    def step(self, metric, update=True):
        current_lr = self.get_lr()
        if current_lr is None:
            current_lr = self.prm['lr']
        if current_lr == 0.0:
            return
        if metric < self.metric_bound:
            lr_factor = 1.0 + self.lr_factor_bound
        else:
            lr_factor = 1.0 / (1.0 + self.lr_factor_bound)
        if update:
            self.metric_bound = metric
        lr_diff = current_lr * (lr_factor - 1.0)
        lr_diff = max(lr_diff, -self.lr_bound)
        new_lr = max(0.0, current_lr + lr_diff)
        self.set_lr(new_lr)
    def lr_decay(self, decay, update=True):
        current_lr = self.get_lr()
        if current_lr is None:
            current_lr = self.prm['lr']
        if current_lr == 0.0:
            return
        if current_lr == 0.0:
            return
        new_lr = current_lr * (1.0 - decay)
        new_lr = max(new_lr, 0.0)
        self.set_lr(new_lr)
        if update:
            self.metric_bound = float('inf')
    def save(self, path):
        torch.save(self.state_dict(), path)
    def load(self, path):
        state_dict = torch.load(path)
        self.load_state_dict(state_dict)
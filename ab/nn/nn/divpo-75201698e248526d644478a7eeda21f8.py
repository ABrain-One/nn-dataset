import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = int(in_channels * expand_ratio)
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False, groups=hidden_dim),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.block(x)
        else:
            return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        out_channels = out_shape[0]
        self.model_name = 'invres_mbconv_3_224_224_48M'
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU6(inplace=True)
        self.last_linear = None
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.last_linear = None
        self.last_linear_dim = 32
        self.features = self.build_features(32, 32, 32, 1, 16, 32, 32, 1.0, 1, False)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, out_channels)

    def build_features(self, in_dim, out_dim, mdims, repeat, repeat_mbconv, repeat_last, out_repeat, expand_ratio, stride, use_se):
        layers = []
        repeat_times = repeat
        repeat_times_mbconv = repeat_mbconv
        repeat_times_last = out_repeat
        for i in range(repeat_times):
            layers += [
                InvertedResidual(in_dim, mdims, stride, expand_ratio),
            ]
            in_dim = mdims
            stride = 1
        for i in range(repeat_times_mbconv):
            layers += [
                InvertedResidual(in_dim, mdims, stride, expand_ratio),
            ]
            in_dim = mdims
            stride = 1
        for i in range(repeat_times_last):
            layers += [
                InvertedResidual(in_dim, out_dim, stride, expand_ratio),
            ]
            in_dim = out_dim
        return nn.Sequential(*layers)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm['lr'] if 'lr' in prm else 0.1,
            momentum=prm['momentum'] if 'momentum' in prm else 0.9,
        )

    def learn(self, train_data):
        self.train()
        for data, target in train_data:
            data, target = data.to(self.device), target.to(self.device)
            self.optimizer.zero_grad()
            output = self(data)
            loss = self.criteria(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

    def __str__(self):
        return self.model_name

    def __repr__(self):
        return self.model_name

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def supported_hyperparameters(self):
        return ['lr', 'momentum']
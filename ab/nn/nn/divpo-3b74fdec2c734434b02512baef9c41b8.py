import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = int(in_channels * expand_ratio)
        self.expand_conv = nn.Conv2d(in_channels, hidden_dim, 1, 1, 0)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.act1 = nn.ReLU(inplace=False)

        self.depthwise_conv = nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.act2 = nn.ReLU(inplace=False)

        self.squeeze_conv = nn.Conv2d(hidden_dim, out_channels, 1, 1, 0)
        self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        if not self.use_res_connect:
            x = self.act1(self.bn1(self.expand_conv(x)))
            x = self.act2(self.bn2(self.depthwise_conv(x)))
            x = self.bn3(self.squeeze_conv(x))
        else:
            x = self.act2(self.bn2(self.depthwise_conv(x)))
        return x

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, self.num_classes)

        self.max_params = 500000

    def build_features(self):
        layers = []
        layers += [
            InvertedResidual(3, 16, 2, 4),
            InvertedResidual(16, 32, 2, 4),
        ]
        self._last_channels = 32
        return nn.Sequential(*layers)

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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    def supported_hyperparameters(self):
        return ['lr', 'momentum']

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def get_loss_and_params(self):
        loss_fn = torch.nn.CrossEntropyLoss()
        params = self.named_parameters()
        return loss_fn, params
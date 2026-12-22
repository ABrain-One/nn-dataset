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
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),

            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),

            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.block(x)
        else:
            return self.block(x)

    def fuse(self):
        for m in self.modules():
            if type(m) == nn.Sequential:
                m.fuse()

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.channels = [32, 16, 32, 64, 128, 128, 256]
        self.inverted_residual = InvertedResidual

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, self.channels[0], kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(self.channels[0]),
            nn.ReLU(inplace=True),

            self.inverted_residual(self.channels[0], self.channels[1], stride=2, expand_ratio=2),
            self.inverted_residual(self.channels[1], self.channels[2], stride=1, expand_ratio=2),
            nn.MaxPool2d(kernel_size=2, stride=2),

            self.inverted_residual(self.channels[2], self.channels[3], stride=2, expand_ratio=2),
            self.inverted_residual(self.channels[3], self.channels[4], stride=1, expand_ratio=2),
            nn.MaxPool2d(kernel_size=2, stride=2),

            self.inverted_residual(self.channels[4], self.channels[5], stride=2, expand_ratio=2),
            self.inverted_residual(self.channels[5], self.channels[6], stride=1, expand_ratio=2),
            nn.AdaptiveAvgPool2d(6),
        )

        self.classifier = nn.Linear(self.channels[-1], num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3))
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
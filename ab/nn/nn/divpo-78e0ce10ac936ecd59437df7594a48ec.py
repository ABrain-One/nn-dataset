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
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.weight_decay = prm.get('weight_decay', 5e-5)
        self.after_conv_channels_1 = 32
        self.after_conv_channels_2 = (self.after_conv_channels_1 * 2) // 3
        inverted_residual_setting = [
            # t, c, n, s
            [3, 32, 1, 2],
            [3, 32, 2, 1],
            [3, 32, 1, 2],
            [3, 32, 1, 1],
            [3, 64, 1, 2],
            [3, 64, 2, 1],
            [3, 64, 1, 2],
            [3, 64, 1, 1],
            [3, 96, 1, 2],
            [3, 96, 3, 1],
            [3, 96, 1, 2],
            [3, 160, 1, 1],
            [3, 160, 2, 1],
            [3, 160, 1, 1],
            [3, 320, 1, 2],
            [3, 320, 1, 1],
            [3, 320, 1, 2],
            [3, 320, 1, 1],
        ]
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, self.after_conv_channels_1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(self.after_conv_channels_1),
            nn.ReLU(inplace=True),
            *self.make_layer(InvertedResidual, inverted_residual_setting, self.after_conv_channels_1, self.after_conv_channels_2),
            nn.Conv2d(self.after_conv_channels_2, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(32 * 6 * 6, self.num_classes)

    def make_layer(self, block, layers, inplanes, outplanes):
        layers = [
            block(inplanes, outplanes, stride=2, expand_ratio=1)
        ]
        return layers

    def forward(self, x):
        x = self.features(x)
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
            weight_decay=self.weight_decay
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
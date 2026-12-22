import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.eps = 1e-6
        self.se_ratio = 0.25
        self.bn_momentum = 0.1
        self.width_mult = 1.0

        hidden_dim = round(inp * self.se_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim, momentum=self.bn_momentum),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim, momentum=self.bn_momentum),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup, momentum=self.bn_momentum),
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
        self.in_channels = in_shape[1]
        self.out_channels = [32, 64, 128, 256, 512]
        self.num_classes = out_shape[0]
        self.expansions = [1, 3, 4, 1, 3]
        self.strides = [1, 2, 2, 2, 1]
        self.dropout = 0.2
        self.kernel_size = 3
        self.stride = 2
        self.act = nn.ReLU6
        self.inplace = True
        self.conv_bn_act = nn.Sequential(
            nn.Conv2d(self.in_channels, self.in_channels, 3, 2, 1, bias=False),
            nn.BatchNorm2d(self.in_channels, momentum=0.1),
            nn.ReLU6(inplace=True)
        )
        self.last_channels = self.in_channels
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout_layer = nn.Dropout(p=self.dropout, inplace=True)
        self.classifier = nn.Linear(self.last_channels, self.num_classes)
        self.train_setup(prm)

    def build_features(self):
        layers = []
        for i, (out_channels, stride, exp) in enumerate(zip(self.out_channels, self.strides, self.expansions)):
            layers.append(InvertedResidual(self.last_channels, out_channels, stride, exp))
            self.last_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv_bn_act(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout_layer(x)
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
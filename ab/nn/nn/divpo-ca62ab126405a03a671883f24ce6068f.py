import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, 3, 1, 1, bias=False)
        self.conv1 = nn.utils.spectral_norm(self.conv1)
        self.conv1 = nn.Sequential(self.conv1, nn.BatchNorm2d(32))
        self.conv1 = nn.Sequential(self.conv1, nn.ReLU(inplace=True))
        self.maxpool = nn.MaxPool2d(2, 2, 0)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1, bias=False)
        self.conv2 = nn.utils.spectral_norm(self.conv2)
        self.conv2 = nn.Sequential(self.conv2, nn.BatchNorm2d(64))
        self.conv2 = nn.Sequential(self.conv2, nn.ReLU(inplace=True))
        self.in_features = 64
        self.in_features = 64
        self.layer1 = self._make_layer(64, 3, 2)
        self.layer2 = self._make_layer(128, 4, 2)
        self.layer3 = self._make_layer(256, 4, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, out_shape[0]).to(self.device)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.device = device

    def _make_layer(self, dim, blocks, stride):
        layer = []
        hidden_dim = dim // 2
        resnet_block = nn.Sequential()
        resnet_block.add_module("1x1_reduce", nn.Conv2d(self.in_features, hidden_dim, 1, stride=stride, bias=False))
        resnet_block.add_module(
            "1x1_reduce_bn", nn.BatchNorm2d(hidden_dim, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        )
        resnet_block.add_module("1x1_reduce_relu", nn.ReLU(inplace=True))
        resnet_block.add_module("conv", nn.Conv2d(hidden_dim, hidden_dim, 3, stride=1, padding=1, bias=False))
        resnet_block.add_module(
            "bn", nn.BatchNorm2d(hidden_dim, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        )
        resnet_block.add_module("conv_relu", nn.ReLU(inplace=True))
        resnet_block.add_module("2x1_expand", nn.Conv2d(hidden_dim, dim, 1, stride=1, bias=False))
        resnet_block.add_module(
            "2x1_expand_bn", nn.BatchNorm2d(dim, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)
        )

        layer.append(resnet_block)
        self.in_features = dim

        return nn.Sequential(*layer)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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
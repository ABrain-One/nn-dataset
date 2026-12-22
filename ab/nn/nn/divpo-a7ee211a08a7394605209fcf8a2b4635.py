import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, 32-128
            # e.g. nn.Sequential(
            #     InvertedResidual(32, 32, 1, 3, 1),
            #     InvertedResidual(32, 64, 32, 3, 1),
            #     InvertedResidual(64, 128, 64, 3, 1)
            # )
            # ... (repeat inverted residual blocks to reach or exceed 500k params)
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 2048),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(2048, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = torch.relu(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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

# Helper class for inverted residual block (if used)
class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio, act_layer):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.act = act_layer
        self.use_res_connect = self.stride == 1 and inp == oup

        layers = []
        if expand_ratio != 1:
            layers.append(conv_3x3_bn(inp, inp * expand_ratio, stride=stride, act_layer=act_layer))
        layers.extend([
            act_layer(inplace=True),
            nn.Conv2d(inp * expand_ratio, oup, 1, stride=stride, bias=False),
            nn.BatchNorm2d(oup),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self._next_layer(x)
        return self._next_layer(x)

    def _next_layer(self, x):
        return self.conv(x)

def conv_3x3_bn(inp, oup, stride, act_layer):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        act_layer(inplace=True)
    )
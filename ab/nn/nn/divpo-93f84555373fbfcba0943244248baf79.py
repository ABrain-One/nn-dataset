import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def conv_bn(inp, oup, stride = 1, leaky = 0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True)
    )

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.features = []

        # Block 0
        self.features.append(conv_bn(in_channels, 32, stride=2, leaky=0.1))
        self.features.append(conv_bn(32, 64, stride=2, leaky=0.1))

        # Block 1
        self.features.append(conv_bn(64, 32, stride=1, leaky=0.1))
        self.features.append(nn.MaxPool2d(2, 2))

        # Block 2
        self.features.append(conv_bn(32, 32, stride=1, leaky=0.1))
        self.features.append(nn.MaxPool2d(2, 2))

        # Block 3
        self.features.append(conv_bn(32, 64, stride=1, leaky=0.1))
        self.features.append(nn.MaxPool2d(2, 2))

        self.features = nn.Sequential(*self.features)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, num_classes)

        self._dropout = nn.Dropout(p=0.0)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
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
        return f"{self.__class__.__name__}(num_classes={self.num_classes}, in_channels={self.in_channels}, dropout={self.dropout})"
    def __str__(self):
        return self.__repr__()
    def __del__(self):
        import gc
        gc.collect()
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = in_channels * expand_ratio
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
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
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.drop_prob = prm.get('dropout', 0.0)
        self.learning_rate = prm.get('lr', 0.001)
        self.momentum = prm.get('momentum', 0.9)
        self.depth = 3
        self.expand_ratio = 4
        self.hidden_dim = 16
        self.num_blocks = [2, 2, 2, 2]

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self.hidden_dim, self.num_classes)

        self.total_params = sum(p.numel() for p in self.parameters())
        assert self.total_params <= 500000, "Total parameters exceed the limit."

    def build_features(self):
        layers = []
        layers.append(
            InvertedResidual(
                in_channels=self.in_channels,
                out_channels=self.hidden_dim,
                stride=2,
                expand_ratio=self.expand_ratio,
            )
        )
        in_channels = self.hidden_dim
        for i in range(len(self.num_blocks)):
            layers.append(
                InvertedResidual(
                    in_channels=in_channels,
                    out_channels=self.hidden_dim,
                    stride=1 if i < len(self.num_blocks) - 1 else 2,
                    expand_ratio=self.expand_ratio,
                )
            )
            in_channels = self.hidden_dim
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=0.00004,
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
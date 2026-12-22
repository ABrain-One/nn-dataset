import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = round(inp * expand_ratio)
        self.use_resampling = stride != 1 and inp != hidden_dim

        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_resampling:
            x = nn.functional.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        out = self.conv(x)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1)
        self.path1 = nn.Sequential(
            InvertedResidual(32, 32, 2, 1),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2)
        )
        self.path2 = nn.Sequential(
            InvertedResidual(32, 32, 2, 1),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2)
        )
        self.path3 = nn.Sequential(
            InvertedResidual(32, 32, 2, 1),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2)
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, out_shape[0])
        self.dropout = nn.Dropout(prm.get('dropout', 0.0))

    def forward(self, x):
        x = self.stem(x)
        p1 = self.path1(x)
        p2 = self.path2(x)
        p3 = self.path3(x)
        x = p1 * p2 * p3
        x = self.pool(x)
        x = x.view(x.size(0), -1)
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
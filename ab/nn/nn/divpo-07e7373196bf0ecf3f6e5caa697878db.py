import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        hidden_dim = int(inp * expand_ratio)
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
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
        self.features = nn.Sequential(
            # Copied from timm.models.efficientnet_v2.EfficientNetV2S
            # Stem: 72x72 -> 180x180
            nn.Conv2d(in_shape[1], 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.Hardswish(),
            # Blocks: 256x256 -> 512x512
            InvertedResidual(16, 16, 1, 3),
            InvertedResidual(16, 24, 2, 3),
            InvertedResidual(24, 24, 1, 3),
            InvertedResidual(24, 48, 2, 3),
            # Blocks: 512x512 -> 720x720
            InvertedResidual(48, 48, 1, 3),
            InvertedResidual(48, 64, 2, 3),
            InvertedResidual(64, 64, 1, 3),
            InvertedResidual(64, 96, 2, 3),
            # Blocks: 720x720 -> 960x960
            InvertedResidual(96, 96, 1, 3),
            InvertedResidual(96, 128, 2, 3),
            InvertedResidual(128, 128, 1, 3),
            InvertedResidual(128, 160, 2, 3),
            # Blocks: 960x960 -> 1200x1200
            InvertedResidual(160, 160, 1, 3),
            InvertedResidual(160, 192, 2, 3),
            InvertedResidual(192, 192, 1, 3),
            InvertedResidual(192, 224, 2, 3),
            # Blocks: 1200x1200 -> 1280x1280
            InvertedResidual(224, 224, 1, 3),
            InvertedResidual(224, 256, 2, 3),
            InvertedResidual(256, 256, 1, 3),
        )
        self.classifier = nn.Linear(256, out_shape[0])

    def forward(self, x):
        x = self.features(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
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
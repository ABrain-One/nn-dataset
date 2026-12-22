import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Helper block: Depthwise Separable Convolution
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        nn.init.kaiming_normal_(self.depthwise.weight, mode='fan_out')
        nn.init.kaiming_normal_(self.pointwise.weight, mode='fan_out')

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1]
        self.num_classes = num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.first_block = DepthwiseSeparableConv(32, 64, kernel_size=3, stride=2, padding=1)
        self.first_block_bn = nn.BatchNorm2d(64)
        self.middle_blocks = nn.Sequential(
            nn.Sequential(
                DepthwiseSeparableConv(64, 64, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(64)
            ),
            nn.Sequential(
                DepthwiseSeparableConv(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                DepthwiseSeparableConv(128, 128, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(128)
            ),
            nn.Sequential(
                DepthwiseSeparableConv(128, 128, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(128),
                DepthwiseSeparableConv(128, 256, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(256),
                DepthwiseSeparableConv(256, 256, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(256)
            ),
            nn.Sequential(
                DepthwiseSeparableConv(256, 256, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(256),
                DepthwiseSeparableConv(256, 512, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(512),
                DepthwiseSeparableConv(512, 512, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(512)
            )
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = nn.functional.relu(x)
        x = self.first_block(x)
        x = self.first_block_bn(x)
        x = nn.functional.relu(x)
        x = self.middle_blocks(x)
        x = self.avg_pool(x)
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
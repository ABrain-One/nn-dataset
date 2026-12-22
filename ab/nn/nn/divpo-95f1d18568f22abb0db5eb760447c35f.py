import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, input_channel, kernel_size, stride, expand_ratio, num_output):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and input_channel == num_output

        hidden_channel = input_channel * expand_ratio
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(input_channel, hidden_channel, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_channel, hidden_channel, kernel_size, stride, (kernel_size-1)//2, groups=hidden_channel, bias=False),
            nn.BatchNorm2d(hidden_channel),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_channel, num_output, 1, 1, 0, bias=False),
            nn.BatchNorm2d(num_output)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device) -> None:
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.inverted_residual_1 = InvertedResidual(input_channel=64, kernel_size=3, stride=1, expand_ratio=3, num_output=16)
        self.inverted_residual_2 = InvertedResidual(input_channel=16, kernel_size=3, stride=2, expand_ratio=3, num_output=32)
        self.inverted_residual_3 = InvertedResidual(input_channel=32, kernel_size=3, stride=2, expand_ratio=3, num_output=64)
        self.inverted_residual_4 = InvertedResidual(input_channel=64, kernel_size=3, stride=2, expand_ratio=3, num_output=96)
        self.inverted_residual_5 = InvertedResidual(input_channel=96, kernel_size=3, stride=1, expand_ratio=3, num_output=96)
        self.inverted_residual_6 = InvertedResidual(input_channel=96, kernel_size=3, stride=1, expand_ratio=3, num_output=192)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(192, num_classes)

        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = self.inverted_residual_1(x)
        x = self.inverted_residual_2(x)
        x = self.inverted_residual_3(x)
        x = self.inverted_residual_4(x)
        x = self.inverted_residual_5(x)
        x = self.inverted_residual_6(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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
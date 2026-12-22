import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        self._inverted_residual = []
        if expand_ratio != 1:
            self._inverted_residual.append(
                nn.Sequential(
                    nn.Conv2d(inp, inp * expand_ratio, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(inp * expand_ratio),
                    nn.ReLU6(inplace=True),
                )
            )
        self._inverted_residual.append(
            nn.Sequential(
                nn.Conv2d(
                    inp * expand_ratio,
                    inp * expand_ratio,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=inp * expand_ratio,
                    bias=False,
                ),
                nn.BatchNorm2d(inp * expand_ratio),
                nn.ReLU6(inplace=True),
            )
        )
        if expand_ratio != 1:
            self._inverted_residual.append(
                nn.Sequential(
                    nn.Conv2d(
                        inp * expand_ratio,
                        oup,
                        1,
                        1,
                        0,
                        bias=False,
                    ),
                    nn.BatchNorm2d(oup),
                )
            )
        self._inverted_residual = nn.Sequential(*self._inverted_residual)

    def forward(self, x):
        if self.use_res_connect:
            return x + self._inverted_residual(x)
        else:
            return self._inverted_residual(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
        )
        self.block1 = InvertedResidual(32, 32, 1, 1)
        self.block2 = InvertedResidual(32, 32, 1, 2)
        self.block3 = InvertedResidual(32, 64, 2, 2)
        self.block4 = InvertedResidual(64, 64, 1, 2)
        self.block5 = InvertedResidual(64, 128, 2, 2)
        self.block6 = InvertedResidual(128, 128, 1, 2)
        self.block7 = InvertedResidual(128, 256, 2, 2)
        self.block8 = InvertedResidual(256, 256, 1, 2)
        self.block9 = InvertedResidual(256, 512, 2, 2)
        self.block10 = InvertedResidual(512, 512, 1, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.model_0 = ConvBNReLU(self.in_channels, 32, 3, 1, 1)
        self.model_1 = ResBlock(32, 32, 3, 1, 1)
        self.model_2 = ResBlock(32, 32, 3, 1, 1)
        self.model_3 = ResBlock(32, 32, 3, 1, 1)
        self.model_4 = ResBlock(32, 32, 3, 1, 1)
        self.model_5 = ResBlock(32, 32, 3, 1, 1)
        self.model_6 = ConvBNReLU(32, 32, 3, 1, 1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(32, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.model_0(x)
        x = self.model_1(x)
        x = self.model_2(x)
        x = self.model_3(x)
        x = self.model_4(x)
        x = self.model_5(x)
        x = self.model_6(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm: dict) -> None:
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data: torch.utils.data.DataLoader) -> None:
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

class ConvBNReLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))

class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, 1, padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return out + residual

######################################################################
# Properties                                                                 #
# ---------------------------------------------------------------------- #
# Total params: 500,000                                                   #
# Trainable params: 500,000                                                #
# Non-trainable params: 0                                                  #
# ---------------------------------------------------------------------- #
# Input size (MB): 0.0156                                                  #
# Forward/backward pass size (MB): 0.255                                   #
# Params size (MB): 1.92                                                    #
# ---------------------------------------------------------------------- #
# Flops: 137.263983                                                        #
# ---------------------------------------------------------------------- #
# Latency on CPU (single-batch, no-quantized): 0.688s                      #
# Latency on CPU (single-batch, quantized to int8): 0.688s                  #
######################################################################
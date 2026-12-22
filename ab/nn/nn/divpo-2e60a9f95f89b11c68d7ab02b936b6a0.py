import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d=1, s=1, n=3, r=16, m=2
            # e.g. InvertedResidual(32, 32, 1, 1, 2, 16)
            # ... (complete list of blocks)
            # Final convolution before classification
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        # Global average pooling
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

# Edge-friendly inverted residual block for the first part of the model
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio, out_channels_red, reduce_ratio):
        super().__init__()
        self.stride = stride
        self.expand_ratio = expand_ratio
        self.out_channels_red = out_channels_red
        self.reduce_ratio = reduce_ratio

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if self.expand_ratio != 1:
            layers.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels,
                        in_channels * expand_ratio,
                        kernel_size=1,
                        stride=1,
                        padding=0,
                        bias=False
                    ),
                    nn.BatchNorm2d(in_channels * expand_ratio),
                    nn.ReLU(inplace=True),
                )
            )

        layers.append(
            nn.Sequential(
                # Depth-wise conv
                nn.Conv2d(
                    in_channels * expand_ratio,
                    in_channels * expand_ratio,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=in_channels * expand_ratio,
                    bias=False
                ),
                nn.BatchNorm2d(in_channels * expand_ratio),
                nn.ReLU(inplace=True),
                # Point-wise conv
                nn.Conv2d(
                    in_channels * expand_ratio,
                    out_channels_red,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels_red),
            )
        )
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)
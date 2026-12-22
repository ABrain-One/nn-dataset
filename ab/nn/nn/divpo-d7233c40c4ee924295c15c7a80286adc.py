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
        # First layer takes in_channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # d = 1, n = 3, s = 1, r = 16, based on GoogleNet-like block
            # e.g. InvertedResidual(32, 32, 1, 16, 1)
            # ... repeat 5 times ...
            # Final projection before classifier
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        # Classifier adapted for input size
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )
        self._initialize_weights()

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

# Edge-friendly inverted residual block for fast inference
class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expansion, act_layer=nn.ReLU6):
        super().__init__()
        self.stride = stride
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.in_channels = in_channels

        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expansion != 1:
            layers.append(
                nn.Conv2d(
                    in_channels,
                    in_channels * expansion,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                    bias=False
                )
            )
            layers.append(nn.BatchNorm2d(in_channels * expansion))
            layers.append(act_layer(inplace=True))
        layers.append(
            nn.Conv2d(
                in_channels * expansion,
                out_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels * expansion,
                bias=False
            )
        )
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(act_layer(inplace=True))
        if not self.use_res_connect:
            layers.append(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    padding=0,
                    bias=False
                )
            )
            layers.append(nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)
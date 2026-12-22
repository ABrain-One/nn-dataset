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
            # e.g. nn.Sequential(
            #     Block(32, 32, 3, 1, 1, 1),
            #     Block(32, 32, 3, 1, 1, 1),
            # )
            # ... add more blocks to reach the param limit ...

            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.4)),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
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

# Optional: helper blocks
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, expand_ratio):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.expand_ratio = expand_ratio

        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        self._expand_conv = None
        self._depthwise_conv = None
        self._project_conv = None

        if self.expand_ratio != 1:
            self._expand_conv = nn.Sequential(
                nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, bias=False),
                nn.BatchNorm2d(in_channels * expand_ratio),
                nn.ReLU(inplace=True),
            )

        self._depthwise_conv = nn.Sequential(
            nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size=kernel_size,
                      stride=stride, padding=padding, groups=in_channels * expand_ratio, bias=False),
            nn.BatchNorm2d(in_channels * expand_ratio),
        )

        self._project_conv = nn.Sequential(
            nn.Conv2d(in_channels * expand_ratio, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self._depthwise_conv(self._expand_conv(x) if self._expand_conv is not None else x)
        else:
            return self._project_conv(self._depthwise_conv(self._expand_conv(x) if self._expand_conv is not None else x))

    def get_params(self):
        params = []
        if self._expand_conv is not None:
            params.extend(self._expand_conv.parameters())
        params.extend(self._depthwise_conv.parameters())
        if self._project_conv is not None:
            params.extend(self._project_conv.parameters())
        return params
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from input shape
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True)
        )
        self._layer = InvertedResidual(32, 32, 1, 1)
        self._layer_1 = InvertedResidual(32, 32, 1, 4)
        self._layer_2 = InvertedResidual(32, 32, 1, 4)
        self._layer_3 = InvertedResidual(32, 64, 2, 4)
        self._layer_4 = InvertedResidual(64, 64, 1, 4)
        self._layer_5 = InvertedResidual(64, 64, 1, 4)
        self._layer_6 = InvertedResidual(64, 96, 2, 4)
        self._layer_7 = InvertedResidual(96, 96, 1, 4)
        self._layer_8 = InvertedResidual(96, 96, 1, 4)
        self._layer_9 = InvertedResidual(96, 160, 2, 6)
        self._layer_10 = InvertedResidual(160, 160, 1, 6)
        self._layer_11 = InvertedResidual(160, 160, 1, 6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(160, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self._layer(x)
        x = self._layer_1(x)
        x = self._layer_2(x)
        x = self._layer_3(x)
        x = self._layer_4(x)
        x = self._layer_5(x)
        x = self._layer_6(x)
        x = self._layer_7(x)
        x = self._layer_8(x)
        x = self._layer_9(x)
        x = self._layer_10(x)
        x = self._layer_11(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

# Please write a single Python class defining a neural network.
# You can use Python libraries imported already, but you must not import any additional libraries.
# You can use built-in functions such as math.sin or numpy.sin, but not sin or math.sin(0).builtin_fn(Tensor) where Tensor is torch.FloatTensor or torch.HalfTensor.
# See example of expected interface in torchvision._transform_video._functional._apply_3d: https://pytorch.org/vision/stable/_modules/torchvision/transforms/_transform_video/_functional.html#_apply_3d
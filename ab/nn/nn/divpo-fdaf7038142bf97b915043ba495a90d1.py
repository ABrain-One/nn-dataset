import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, bias=False, groups=hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.downsample(x) if self.stride == 1 else out
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 128, 2, 2)
        self.layer4 = self._make_layer(128, 256, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        for param in self.stem.parameters():
            param.requires_grad = True

        for param in self.layer1.parameters():
            param.requires_grad = True

        for param in self.layer2.parameters():
            param.requires_grad = True

        for param in self.layer3.parameters():
            param.requires_grad = True

        for param in self.layer4.parameters():
            param.requires_grad = True

        for param in self.classifier.parameters():
            param.requires_grad = True

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [Block(in_channels, out_channels, stride, expansion=6)]
        in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Block(in_channels, out_channels, stride=1, expansion=6))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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

    def get_complexity(self):
        return get_nn_complexity_params(self, w_bits=8, a_bits=8, fuse=True)

def get_nn_complexity_params(model, w_bits=8, a_bits=8, fuse=True):
    parameters = {
        "w_bit": w_bits,
        "a_bit": a_bits,
        "macs": 0,
        "params": 0,
        "fused_macs": 0,
        "fused_params": 0
    }
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            layer_parameters = layer.state_dict()
            weight = layer_parameters["weight"]
            parameters["macs"] += weight.shape[1] * weight.shape[2] * weight.shape[3]
            parameters["params"] += weight.numel()
            if fuse:
                if isinstance(layer, nn.Conv2d) and layer.padding_mode == "zeros":
                    _C = 1
                    _H = weight.shape[2] + 2 * layer.padding[0]
                    _W = weight.shape[3] + 2 * layer.padding[1]
                    _S = layer.stride[0] * layer.stride[1]
                    _P = layer.dilation[0] * layer.dilation[1]
                    if _P == 1 and _H == _W == 1 and _C == _S:
                        parameters["fused_macs"] += weight.shape[1]
                        parameters["fused_params"] += weight.numel()
        elif isinstance(layer, nn.BatchNorm2d):
            if not layer.track_running_stats:
                layer_parameters = layer.state_dict()
                beta = layer_parameters["weight"]
                parameters["params"] += beta.numel()
        elif isinstance(layer, (nn.ReLU, nn.MaxPool2d)):
            continue
        else:
            raise NotImplementedError(f"Unsupported layer type {type(layer)}")
    return parameters["macs"], parameters["params"]

_complexity = Net.get_complexity

def supported_hyperparameters():
    return {'lr', 'momentum'}
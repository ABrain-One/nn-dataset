import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.stride = stride
        self.out_channels = out_channels
        self.use_res_connect = stride == 1 and in_channels == out_channels

        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, stride, 1, bias=False, groups=hidden_channels)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, 1, 1, 0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        if self.use_res_connect:
            residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.use_res_connect:
            out = out + residual
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 2, 6)
        self.layer3 = self._make_layer(64, 128, 2, 6)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, num_classes)

        for param in self.stem.parameters():
            param.requires_grad = True

        for param in self.layer1.parameters():
            param.requires_grad = True

        for param in self.layer2.parameters():
            param.requires_grad = True

        for param in self.layer3.parameters():
            param.requires_grad = True

        for param in self.classifier.parameters():
            param.requires_grad = True

        self._count_params()

    def _make_layer(self, in_channels, out_channels, num_blocks, expansion):
        strides = [1] + [2] * (num_blocks - 1)
        layers = []
        layers.append(Block(in_channels, out_channels, strides[0], expansion))
        for i in range(1, num_blocks):
            layers.append(Block(out_channels, out_channels, strides[i], expansion))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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

    def _count_params(self):
        total_params = 0
        for layer in self.children():
            if isinstance(layer, nn.Conv2d) or isinstance(layer, nn.BatchNorm2d) or isinstance(layer, nn.Linear):
                total_params += layer.weight.numel()
                if layer.bias is not None:
                    total_params += layer.bias.numel()
        self._params = total_params
        print(f"Total Parameters: {total_params}")
                                             
    def get_param_count(self):
        return self._params
                                             
    def get_memory_size(self, in_shape):
        input_size = in_shape[1] * 32 * 32  # assuming 32x32 input size
        model_size = self._params / 1000000.0  # convert to Mega-Params
        approx_size_per_forward = model_size * input_size / 1000.0  # convert to MegaBytes (MB)
        return approx_size_per_forward
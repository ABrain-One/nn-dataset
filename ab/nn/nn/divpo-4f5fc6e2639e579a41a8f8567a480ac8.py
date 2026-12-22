import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        self.expand_ratio = expansion
        self.out_channels = out_channels
        self.stride = stride

        self.use_resdiual = self.expand_ratio != 1 and stride == 1
        self.conv1 = nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels * expansion)
        self.conv2 = nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False)
        self.bn2 = nn.BatchNorm2d(in_channels * expansion)
        self.conv3 = nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        if not self.use_resdiual:
            self.skip = nn.Sequential()
        else:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.use_resdiual:
            out = out + self.skip(x)
        else:
            out = out
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            Block(32, 32, expansion=6),
            Block(32, 32, expansion=6),
            nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, groups=32, bias=False),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
            )
        )
        self.layer1 = self._make_layer(64, 64, 3, 1)
        self.layer2 = self._make_layer(64, 128, 3, 2)
        self.layer3 = self._make_layer(128, 256, 3, 2)
        self.layer4 = self._make_layer(256, 512, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, stride=1))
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_depth(self):
        return self._get_depth(self.stem) + 1

    def _get_depth(self, container):
        max_depth = 0
        for obj in container:
            if hasattr(obj, "children") and len(obj.children) > 0:
                module_depth = self._get_depth(obj.children)
                max_depth = max(max_depth, module_depth)
            max_depth = max(max_depth, getattr(obj, "depth", 0))
        return max_depth + 1

    def get_image_size(self, start=32):
        height = start
        width = start
        for mp, _ in reversed(list(self._get_id_and_mod_by_name("pool").items())):
            height = math.floor(height / 2)
            width = math.floor(width / 2)
        return height, width

    def _get_id_and_mod_by_name(self, name, _id=1, _module=None):
        if _module is None:
            _module = self
        if len(_module._submodules) == 0:
            if hasattr(_module, name):
                return _id, _module
        for name, obj in _module._submodules.items():
            new_id, mod = self._get_id_and_mod_by_name(name, _id, obj)
            if mod is not None:
                return new_id, mod
        return 0, None
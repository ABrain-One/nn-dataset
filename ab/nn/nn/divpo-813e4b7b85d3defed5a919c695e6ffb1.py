import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1, se_ratio=0.25):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        hidden_dim = int(in_channels * expand_ratio)
        self.use_se = se_ratio is not None and se_ratio > 0

        if self.use_se:
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
                nn.Sigmoid()
            )

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

        if self.stride == 1 and in_channels == out_channels:
            self.identity = True
            self.id_conv = nn.Sequential(
                nn.BatchNorm2d(in_channels),
                nn.Conv2d(in_channels, out_channels, 1, stride, 0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.identity = False

    def forward(self, x):
        if self.stride == 1 and self.identity:
            out = x + self.id_conv(x)
        else:
            out = self.conv(x)

        if self.use_se:
            out = out * self.se(x)

        return out


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.in_channels = in_channels
        self.first_conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer1 = self._make_layer(Block, 32, 32, 3, 1)
        self.layer2 = self._make_layer(Block, 32, 64, 3, 2)
        self.layer3 = self._make_layer(Block, 64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def _make_layer(self, block, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.first_conv(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_equivalent_channels(model, target_params):
    total_params = 0
    for v in model.state_dict().values():
        total_params += v.numel()
        if total_params >= target_params:
            return v.numel()
    return None

def prune_channels(model, target_params):
    for name, layer in reversed(model._modules.items()):
        if isinstance(layer, nn.Conv2d):
            current_params = layer.in_channels * layer.out_channels * (layer.kernel_size[0] * layer.kernel_size[1] + 1)
            if current_params > target_params:
                new_channels = get_equivalent_channels(layer, target_params)
                if new_channels is not None:
                    new_in_channels = layer.in_channels
                    new_out_channels = new_channels // (layer.kernel_size[0] * layer.kernel_size[1] + 1)
                    layer = layer.clone(
                        in_channels=new_in_channels,
                        out_channels=new_out_channels,
                        kernel_size=layer.kernel_size,
                        stride=layer.stride,
                        padding=layer.padding,
                        dilation=layer.dilation,
                        groups=layer.groups,
                        bias=layer.bias is not None
                    )
                    return layer
        elif isinstance(layer, nn.Sequential):
            for l in layer._modules.values():
                if isinstance(l, nn.Conv2d):
                    current_params = l.in_channels * l.out_channels * (l.kernel_size[0] * l.kernel_size[1] + 1)
                    if current_params > target_params:
                        new_channels = get_equivalent_channels(layer, target_params)
                        if new_channels is not None:
                            new_in_channels = l.in_channels
                            new_out_channels = new_channels // (l.kernel_size[0] * l.kernel_size[1] + 1)
                            new_layer = l.clone(
                                in_channels=new_in_channels,
                                out_channels=new_out_channels,
                                kernel_size=l.kernel_size,
                                stride=l.stride,
                                padding=l.padding,
                                dilation=l.dilation,
                                groups=l.groups,
                                bias=l.bias is not None
                            )
                            model._modules[name] = new_layer
                            return new_layer

def prune_model_to_size(model, target_params, prm):
    total_params = 0
    for v in model.state_dict().values():
        total_params += v.numel()

    while total_params > target_params:
        layer = prune_channels(model, target_params)
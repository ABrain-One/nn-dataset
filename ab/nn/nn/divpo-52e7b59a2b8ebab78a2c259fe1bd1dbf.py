import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device
    return net

def get_input_shape(dataset):
    return (3, 32, 32) if len(dataset[0][0].shape) == 3 else (32, 32, 3)

def design_model(in_shape, out_shape, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    params = prm.get('params', 500000)
    device_available = 'cuda' if torch.cuda.is_available() else 'cpu'

    try:
        model = Net(in_shape, out_shape, prm, device_available)
        current_params = count_params(model)
    except ValueError:
        return None

    while count_params(model) > params:
        for layer in model.children():
            for name, child in layer.named_children():
                if name == 'layer3':
                    if isinstance(child, nn.Sequential):
                        for idx, layer_ in enumerate(child):
                            if idx == 2:  # Reduce channel count in layer3
                                if isinstance(layer_, nn.Conv2d):
                                    new_channels = layer_.in_channels - 16
                                    if new_channels > 0:
                                        child[idx] = nn.Conv2d(
                                            new_channels, new_channels,
                                            kernel_size=3, stride=1, padding=1
                                        ).to(device_available)
                                        break
                                else:
                                    raise ValueError("Unexpected layer type")
                    break

        model.load_state_dict(model.state_dict())
        current_params = count_params(model)

    for layer in model.children():
        if isinstance(layer, nn.Sequential):
            for idx, layer_ in enumerate(layer):
                if idx < 3:  # Modify layer1, layer2, and layer3
                    if isinstance(layer_, nn.Conv2d):
                        if idx == 0:  # layer1
                            layer_[0] = nn.Conv2d(
                                layer_.in_channels, 32,
                                kernel_size=3, stride=1, padding=1
                            ).to(device_available)
                            layer_[0].weight.data.copy_(
                                layer_.weight.data[:, :32, :, :]
                            )
                            layer_.out_channels = 32
                        elif idx == 1:  # layer2
                            layer_[0] = nn.Conv2d(
                                32, 32,
                                kernel_size=3, stride=1, padding=1
                            ).to(device_available)
                            layer_[0].weight.data.copy_(
                                layer_.weight.data[:, :32, :, :]
                            )
                            layer_.out_channels = 32
                        else:  # layer3
                            layer_[0] = nn.Conv2d(
                                32, 64,
                                kernel_size=3, stride=1, padding=1
                            ).to(device_available)
                            layer_[0].weight.data.copy_(
                                layer_.weight.data[:, :64, :, :]
                            )
                            layer_.out_channels = 64

    return train_setup(model, prm)
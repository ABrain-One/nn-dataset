import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    return net, device

def get_input_shape(data_shape):
    return (3, 32, 32) if len(data_shape) == 2 else (data_shape[0], 3, 32, 32)

def check_shape(in_shape):
    return True

def get_model_complexity_info(in_shape, out_shape, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    dummy_input = torch.randn(in_channels, 32, 32, device='cpu')
    net = Net(in_shape, out_shape, prm, device='cpu')
    net_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    flops, _ = torchvision.utils.flops_counter._count_conv_flops_params(net, dummy_input)
    return flops, net_params

def create_model(in_shape, out_shape, prm):
    key = list(prm.keys())[0]
    val = prm[key]
    if isinstance(val, list):
        val = val[0]
    if isinstance(val, float):
        val = round(val * 100) / 100  # round to 2 decimal places
    if isinstance(val, int):
        val = max(val, 1)
    if key == 'lr':
        val = val / 10
    if key == 'momentum':
        val = round(val * 1.1, 2)

    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    net = Net(in_channels, out_shape, prm, device='cpu')
    flops, params = get_model_complexity_info(in_shape, out_shape, prm)

    # Adjust learning rate and momentum based on complexity
    if flops > 2000000000:
        prm[key] = val * 1.5
    elif flops > 1000000000:
        prm[key] = val * 1.25
    elif flops > 800000000:
        prm[key] = val * 1.1
    else:
        prm[key] = val

    # Validate the learning rate and momentum after adjustment
    if prm[key] < 0.001:
        prm[key] = 0.001
    elif prm[key] > 0.999:
        prm[key] = 0.999

    # Ensure the final model parameters do not exceed the limit
    while params > 500000:
        for layer in net.children():
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                layer.out_features = round(layer.out_features * 0.9)
                params = sum(p.numel() for p in net.parameters() if p.requires_grad)
                if params <= 500000:
                    break
            elif isinstance(layer, nn.BatchNorm2d):
                layer.num_features = round(layer.num_features * 0.9)
                params = sum(p.numel() for p in net.parameters() if p.requires_grad)
                if params <= 500000:
                    break
            else:
                # Remove blocks or reduce their output channels
                for idx, child in enumerate(list(layer)):
                    if isinstance(child, (nn.Conv2d, nn.Linear)):
                        child.out_features = round(child.out_features * 0.9)
                        params = sum(p.numel() for p in net.parameters() if p.requires_grad)
                        if params <= 500000:
                            break
                    elif isinstance(child, nn.BatchNorm2d):
                        child.num_features = round(child.num_features * 0.9)
                        params = sum(p.numel() for p in net.parameters() if p.requires_grad)
                        if params <= 500000:
                            break

    return net
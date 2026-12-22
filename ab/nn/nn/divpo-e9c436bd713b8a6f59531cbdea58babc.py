import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # compatible with both (C, H, W) and (batch, channels, height, width) inputs
        num_classes = out_shape[0]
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
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

    def get_spatial_info(self, input_shape):
        # Manually calculate spatial size after conv layers
        x = torch.zeros(input_shape)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        _, _, H, W = x.shape
        return (H, W)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net.to(device)

def get_input_shape(input_size):
    # Compatible with (C, H, W) and (batch, channels, height, width)
    if isinstance(input_size, tuple):
        return (3, 32, 32)  # (channels, height, width) for edge-friendly input
    return (32, 32)  # (height, width) for single-channel input

def learn(dataset):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for data, target in dataset:
        data = data.to(device)
        target = target.to(device)
        optimizer = torch.optim.SGD(params, lr=0.01, momentum=0.9)
        for inputs, labels in dataset:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = F.cross_entropy(outputs, labels)
            loss.backward()
            optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model(in_shape, out_shape, prm):
    input_size = in_shape[1] if len(in_shape) == 4 else None  # (batch, channels, height, width) or (channels, height, width)
    in_channels = get_input_shape(input_size)[0]
    total_params = 500000

    params = {}
    for kernel_size in [3, 5]:
        layer_size = (in_channels * 32 * kernel_size * kernel_size) + (32 * 32 * 32)
        layer_size += (32 * 3 * 32 * kernel_size * kernel_size) + (32 * 32 * 64)
        layer_size += (64 * 3 * 64 * kernel_size * kernel_size) + (64 * 64 * 128)
        layer_size += 128 * 6 * 6 * 128
        if layer_size <= total_params:
            params['kernel_size'] = kernel_size
            params['layer_size'] = layer_size
        else:
            break

    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    model.layer1 = nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=params['kernel_size'], padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True)
    )
    model.layer2 = nn.Sequential(
        nn.Conv2d(32, 32, kernel_size=params['kernel_size'], padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2)
    )
    model.layer3 = nn.Sequential(
        nn.Conv2d(32, 64, kernel_size=params['kernel_size'], padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2, stride=2)
    )
    model.classifier = nn.Linear(64 * 8 * 8, out_shape[0])

    learn(train_data)
    return model, count_params(model)
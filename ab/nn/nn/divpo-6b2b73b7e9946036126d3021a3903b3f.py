import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_device_and_dtype(device, dtype):
    if dtype != torch.float32:
        return False, 'Must use torch.float32 dtype'
    if device.type != 'cpu' and device.type != 'cuda':
        return False, 'Must use either CPU or CUDA device'
    return True, ''

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    valid, why = check_device_and_dtype(device, torch.float32)
    if not valid:
        raise RuntimeError(why)

    model_size = prm.get('model_size', 0.5)
    if model_size > 0.5:
        raise ValueError(f'model_size too large: {model_size}')

    total_channels = in_shape[1]
    target_params = 500000 * model_size
    channels_per_layer = [int(total_channels * 0.1 * (i % 3 + 1)) for i in range(7)]
    final_channels = round_channels(channels_per_layer, target_params, 32)
    in_channels = in_shape[1]

    print(f'Designing model with {target_params} params, aiming for {final_channels} out channels per layer...')
    print(f'Input channels: {in_channels}, channels per layer: {channels_per_layer}')

    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **prm
    }

    model = Net(in_shape, out_shape, prm, device)
    print('Model architecture:')
    print(model)
    print('Total parameters:', count_params(model))
    return model

def round_channels(channels_per_layer, target_params, min_channels):
    total_channels = sum(channels_per_layer)
    if total_channels <= target_params:
        return max(min_channels, total_channels)

    channels_per_layer.sort(reverse=True)
    channels_used = 0
    for channels in channels_per_layer:
        if channels_used + channels <= total_channels - target_params:
            channels_used += channels
        else:
            return max(min_channels, channels_used + (target_params - total_channels))
    return max(min_channels, channels_used)

def train_setup(model, prm):
    model.train_setup(prm)
    model.criteria[0].weight = nn.Parameter(torch.FloatTensor(out_shape))
    model.criteria[0].bias = nn.Parameter(torch.FloatTensor(out_shape))
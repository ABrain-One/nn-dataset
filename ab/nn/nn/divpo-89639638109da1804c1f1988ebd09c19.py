import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.pool(self.bn1(self.conv1(x)))
        x = self.pool(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x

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

    def get_complexity(self):
        return sum(p.numel() for p in self.parameters())

def check_shape(in_shape):
    return True

def get_equivalent_channels(in_channels):
    return in_channels

def get_equivalent_params(model):
    return sum(p.numel() for p in model.parameters())

def get_kernel_size(model):
    for param_tensor in model.state_dict():
        if 'weight' in param_tensor:
            return model.state_dict()[param_tensor].shape
    return None

def get_stride(model):
    for param_tensor in model.state_dict():
        if 'weight' in param_tensor:
            return model.state_dict()[param_tensor].shape[2]
    return None

def get_padding(model):
    for param_tensor in model.state_dict():
        if 'weight' in param_tensor:
            return (model.state_dict()[param_tensor].shape[2] - 1) // 2
    return None

def get_out_channels(model):
    for param_tensor in model.state_dict():
        if 'weight' in param_tensor:
            return model.state_dict()[param_tensor].shape[0]
    return None

def get_out_height(in_shape, model):
    in_height = in_shape[2]
    kernel_size = get_kernel_size(model)
    stride = get_stride(model)
    padding = get_padding(model)
    return (in_height + 2 * padding - kernel_size) // stride + 1

def get_out_width(in_shape, model):
    in_width = in_shape[3]
    kernel_size = get_kernel_size(model)
    stride = get_stride(model)
    padding = get_padding(model)
    return (in_width + 2 * padding - kernel_size) // stride + 1

def get_out_shape(in_shape, model):
    in_channels = get_equivalent_channels(in_shape[1])
    out_channels = get_out_channels(model)
    out_height = get_out_height(in_shape, model)
    out_width = get_out_width(in_shape, model)
    return torch.tensor([in_channels, out_channels, out_height, out_width], dtype=torch.float32)

def train_setup(prm, model, device):
    model.train_setup(prm)
    model.to(device)

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def validate_prm(prm):
    return prm is not None

def make_train_data(dataset):
    return torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

def design_model(in_shape, out_shape, prm):
    assert validate_prm(prm)
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    complexity = get_complexity(model)
    assert complexity <= 500000

    train_data = make_train_data(torchvision.datasets.CIFAR10(root='.', train=True, download=True,
                                                               transform=torchvision.transforms.ToTensor()))
    train_setup(prm, model, device)
    learn(model, train_data, prm)

    out_shape = get_out_shape(in_shape, model)
    return model, out_shape

import torchvision

def get_equivalent_channels(in_channels):
    return in_channels

def get_out_channels(model):
    if isinstance(model, nn.Conv2d):
        return model.out_channels
    elif isinstance(model, nn.Sequential) and isinstance(model[0], nn.Conv2d):
        return model[0].out_channels
    else:
        return None

def get_out_height(in_shape, model):
    in_height = in_shape[2]
    kernel_size = model.kernel_size[0] if isinstance(model, nn.Conv2d) else 1
    stride = model.stride[0] if isinstance(model, nn.Conv2d) else 1
    padding = model.padding[0] if isinstance(model, nn.Conv2d) else 0
    return (in_height + 2 * padding - kernel_size) // stride + 1

def get_out_width(in_shape, model):
    in_width = in_shape[3]
    kernel_size = model.kernel_size[0] if isinstance(model, nn.Conv2d) else 1
    stride = model.stride[0] if isinstance(model, nn.Conv2d) else 1
    padding = model.padding[0] if isinstance(model, nn.Conv2d) else 0
    return (in_width + 2 * padding - kernel_size) // stride + 1

def get_out_shape(in_shape, model):
    in_channels = get_equivalent_channels(in_shape[1])
    out_channels = get_out_channels(model)
    out_height = get_out_height(in_shape, model)
    out_width = get_out_width(in_shape, model)
    return torch.tensor([in_channels, out_channels, out_height, out_width], dtype=torch.float32)
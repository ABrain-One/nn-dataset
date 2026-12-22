import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()


def train_setup(net, prm):
    net.train_setup(prm)
    params_total = sum(p.numel() for p in net.parameters())
    assert params_total <= 500000, f"Total parameter count {params_total} exceeds limit of 500000"

def count_params(model):
    return sum(p.numel() for p in model.parameters())

def train_setup(net, prm):
    net.train_setup(prm)
    total_params = count_params(net)
    assert total_params <= 500000, f"Model is too large (got {total_params} params)"

def get_input_shape(channels_first):
    if channels_first:
        return (3, 32, 32)  # (C, H, W) for CIFAR-10
    return (32, 32, 3)  # (H, W, C) for CIFAR-10

def closest_multiple_32(num):
    return (num + 31) // 32 * 32

def calculate_output_shape(input_shape, kernel_size, stride=1, padding=0):
    h, w = input_shape[1:]
    kh, kw = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
    out_h = (h + 2 * padding - kh) // stride + 1
    out_w = (w + 2 * padding - kw) // stride + 1
    return (input_shape[0], out_h, out_w)

def design_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **{k: v for k, v in prm.items() if k in supported_hyperparameters()}
    }
    channels_first = in_shape[0] == 3
    input_channels = in_shape[1] if channels_first else in_shape[0]
    in_channels_closest = closest_multiple_32(input_channels)
    input_shape = get_input_shape(channels_first)
    device = torch.device('cpu')

    if in_channels_closest != input_channels:
        in_channels_diff = in_channels_closest - input_channels
        if in_channels_diff <= 3:
            pad_value = (in_channels_diff // 2, in_channels_diff - (in_channels_diff // 2))
            pad_layer = nn.ConstantPad2d(pad_value, 0)
            prm['pad'] = in_channels_closest
            in_shape = (in_channels_closest, *in_shape[1:]) if channels_first else (in_channels_closest, *in_shape[1:][::-1])
        else:
            raise ValueError(f"Cannot pad from {input_channels} to {in_channels_closest} channels.")

    kernel_size = 3
    stride = 2
    pad_value = (0, 1, 1)
    pad_layer = nn.ConstantPad2d(pad_value, 0)
    input_shape = (in_shape[0], in_shape[1] + 1, in_shape[2] + 1) if channels_first else (in_shape[0], in_shape[2] + 1, in_shape[1] + 1)
    out_shape = calculate_output_shape(input_shape, kernel_size, stride)

    model = Net(in_shape, out_shape, prm, device)
    train_setup(model, prm)
    return model

in_shape = (3, 32, 32)  # (C, H, W) for channels-first
out_shape = (10,)
prm = {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.2}

model = design_model(in_shape, out_shape, prm)
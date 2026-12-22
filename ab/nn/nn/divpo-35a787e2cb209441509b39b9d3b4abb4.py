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
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_prepare(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def learn(net, train_data):
    net.learn(train_data)

def params(net):
    return net.count_params()

def get_input_shape(dataset):
    # adhere to in_shape contract: (C, H, W) channels-first
    return (3, 32, 32)

def output_shape(net, in_shape):
    # Generate a dummy input to find the correct output shape of the model (should be one-dimensional, (num_classes,))
    dummy_input = torch.zeros((1, *in_shape), dtype=torch.float32)
    with torch.no_grad():
        output = net(dummy_input)
    return tuple(output.shape)

def closest_dimensions(shape, total_dim_limit):
    # Find the closest integer dimensions that multiply to give the target shape size and are not over the parameter limit
    closest = None
    best_diff = float('inf')
    for channels in range(1, 6):
        for height in range(16, 32):
            for width in range(16, 32):
                total_dim = channels * height * width
                if total_dim <= total_dim_limit and abs(shape - (channels, height, width)) < best_diff:
                    closest = (channels, height, width)
                    best_diff = abs(shape - (channels, height, width))
    return closest

def adjust_dimensions(in_shape, out_shape, total_dim_limit):
    # Generate a new output shape that multiplies to the target shape size and is under the parameter limit
    in_channels, in_height, in_width = in_shape[1:]
    target_size = in_channels * in_height * in_width
    closest_shape = closest_dimensions(target_size, total_dim_limit)
    if closest_shape is None:
        raise ValueError("Unable to adjust dimensions within parameter limit.")
    return (in_shape[0],) + closest_shape

def create_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **prm
    }
    total_dim_limit = 500000
    in_shape = adjust_dimensions(in_shape, out_shape, total_dim_limit)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return model
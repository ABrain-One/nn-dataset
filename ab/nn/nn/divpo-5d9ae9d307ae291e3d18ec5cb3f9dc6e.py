import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        self.stride = stride
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.expanded_channels = in_channels * expansion

        self.conv1 = nn.Conv2d(in_channels, self.expanded_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.expanded_channels)
        self.act = nn.ReLU6(inplace=True)

        self.depthwise_conv = nn.Conv2d(self.expanded_channels, self.expanded_channels, kernel_size=3, stride=stride, padding=1, groups=self.expanded_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(self.expanded_channels)

        self.conv3 = nn.Conv2d(self.expanded_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride == 1 and in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)

        out = self.depthwise_conv(out)
        out = self.bn2(out)
        out = self.act(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.stride != 1 or self.in_channels != self.out_channels:
            x = self.shortcut(x)

        return self.act(out + x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.in_channels = in_channels
        self.in_size = (32 // 32)  # Assuming input size is divisible by 32 for simplicity

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expansion=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1, expansion=6),
            nn.AdaptiveAvgPool2d((self.in_size, self.in_size))
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * self.in_size * self.in_size, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def render_hyperparameters():
    return {'lr': 0.01, 'momentum': 0.9}

def get_train_parameters(prm):
    return {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}

def get_model_specs(in_shape, out_shape):
    prm = {'lr': 0.01, 'momentum': 0.9}
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    for data_size in [32, 128]:
        model.in_size = data_size // 32
        in_channels = model.in_channels
        input_shape = (in_channels, data_size, data_size)
        models = torch.nn.Sequential(
            nn.ConstantPad3d((0, 0, 0, 0, 0, 0), 0),
            model,
            nn.ConstantPad3d((0, 0, 0, 0, 0, 0), 0)
        )
        prm = get_train_parameters(prm)
        total_params = sum(p.numel() for p in models.parameters())
        if total_params > 500000:
            continue
        latency = models(torch.zeros(*((1,) + input_shape)))
        return models, latency, total_params
    raise ValueError("No model size meets the constraints.")

def get_model(in_shape, out_shape, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    models, latency, total_params = get_model_specs((in_channels, 32, 32), out_shape)
    return models
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        self.in_size = (32, 32)  # CIFAR-10 input size
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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

def get_best_channels(in_shape, prm, device):
    model = Net(in_shape, out_shape=(1,), prm=prm, device=device)
    try:
        prm_clone = prm.copy()
        prm_clone['lr'], prm_clone['momentum'] = 0.01, 0.9  # dummy values that will not affect channel search
        train_data = [torch.empty((1, *in_shape)), torch.empty(1)]
        model.train_setup(prm_clone)
        for channels in range(32, 129, 8):
            model.features[1] = Block(in_channels=in_shape[1], out_channels=channels)
            model.features[5] = Block(in_channels=channels, out_channels=channels, stride=1)
            model.features[7] = Block(in_channels=channels, out_channels=channels, stride=1)
            if count_params(model) <= 500000:
                in_channels = channels
            else:
                break
        _ = model.features[5](torch.empty(1, in_channels, *in_shape[2:]))
    finally:
        model.features[5] = Block(in_channels=in_channels, out_channels=in_channels, stride=1)
        model.features[7] = Block(in_channels=in_channels, out_channels=in_channels, stride=1)
        in_channels = in_shape[1]
    return in_channels

def plan_channels(in_shape, prm, device):
    return get_best_channels(in_shape, prm, device)

def create_model(in_shape, out_shape, prm, device):
    in_channels = plan_channels(in_shape, prm, device)
    return Net(in_shape, out_shape, prm, device)

def get_best_channels(in_shape, prm, device):
    return plan_channels(in_shape, prm, device)

def supported_hyperparameters():
    return {'lr', 'momentum'}
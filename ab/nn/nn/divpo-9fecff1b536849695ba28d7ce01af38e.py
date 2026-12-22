import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden guidance
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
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
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.maxpool1(x)
        x = self.layer1(x)
        x = self.layer2(x)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cpu')  # ensure evaluation (CIFAR-10 is small enough for CPU)
    net.train_setup(prm)
    return net.to(device)

def get_input_shape(dataset):
    # Adhere to the overridden guidance: return (batch, channels, height, width)
    return (1, 3, 32, 32) if len(dataset[0][0].shape) == 4 else (3, 32, 32)

def estimate_complexity(in_shape):
    # Estimate the complexity based on the input shape and the provided layers
    # This is a rough estimate and does not account for all potential optimizations
    dummy_input = torch.zeros(in_shape)
    total_params = sum(p.numel() for p in Net(in_shape, (10,), {'lr': 0.01, 'momentum': 0.9}, torch.device('cpu')).parameters())
    flops = torch.flops(Net(in_shape, (10,), {'lr': 0.01, 'momentum': 0.9}, torch.device('cpu')), dummy_input)
    return total_params, flops

def create_model(in_shape, out_shape, prm):
    total_params, _ = estimate_complexity(in_shape)
    return Net(in_shape, out_shape, prm, torch.device('cpu')) if total_params <= 500000 else None

def supported_hyperparameters():
    return {'lr', 'momentum'}
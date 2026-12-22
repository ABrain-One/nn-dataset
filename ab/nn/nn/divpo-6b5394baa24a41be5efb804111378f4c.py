import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        self.in_size = (32 // 32) * 32  # Max size divisible by 32 for square input
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (6, 6))
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device
    return net.to(device)

def get_input_shape(in_size, channels):
    return (channels, in_size, in_size)

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def train_dataset(net, prm):
    from torchvision import datasets, transforms
    transform = transforms.Compose([
        transforms.Resize((net.in_size, net.in_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    train_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    return train_dataset

def closest_shape(shape, patch_size):
    return (int(shape[0] // patch_size * patch_size), int(shape[1] // patch_size * patch_size))

def create_model(in_shape, out_shape, prm):
    in_size = closest_shape(in_shape, 32)[1]
    in_channels = in_shape[1] if len(in_shape) == 3 else in_shape[0]
    net = Net(get_input_shape(in_size, in_channels), out_shape, prm, device='cpu')
    prm['lr'] = 0.01 if 'lr' not in prm else prm['lr']
    net = train_setup(net, prm)
    params = count_params(net)
    assert params <= 500000, f"Total parameters: {params} exceeds limit of 500000"
    return net, train_dataset(net, prm)
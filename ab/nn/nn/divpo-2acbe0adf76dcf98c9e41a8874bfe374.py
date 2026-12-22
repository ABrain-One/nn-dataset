import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.features = self.build_features(self.in_channels)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(True),
            nn.Linear(1024, self.num_classes)
        )

    def build_features(self, in_channels):
        layers = []
        layers += [
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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

def init_train(net, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net(torch.zeros(1, *net.in_channels, 32, 32).to(device))
    net.train_setup(prm)
    return net.criteria, net.optimizer

def get_input_shape(in_channels, height, width):
    return (1, in_channels, height, width) if isinstance(in_channels, int) else (in_channels, height, width)

def train(net, prm, train_data):
    criteria, optimizer = init_train(net, prm)
    net.learn(train_data)
    return net.get_weights()

def get_baseline_shape():
    return (1, 3, 32, 32)

def get_optimal_shape(in_shape):
    in_channels = in_shape[1] if len(in_shape) == 4 else 3
    height = in_shape[2]
    width = in_shape[3]
    channels = [32, 32, 64, 64]
    input_height = input_width = 32
    for c in channels:
        kernel_size = 3
        padding = (kernel_size - 1) // 2
        effective_height = input_height + 2 * padding
        effective_width = input_width + 2 * padding
        stride = 2
        input_height = (effective_height - kernel_size) // stride + 1
        input_width = (effective_width - kernel_size) // stride + 1
        height, width = input_height, input_width
    return (1, in_channels, height, width)

def allocate_resources(prm):
    in_shape = get_baseline_shape()
    pruned_shape = get_optimal_shape(in_shape)
    net = Net(pruned_shape, out_shape=(10,), prm=prm, device=torch.device("cpu"))
    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return total_params <= 500000

def run_training(prm):
    try:
        in_shape = get_baseline_shape()
        assert allocate_resources(prm)
        net = Net(in_shape, out_shape=(10,), prm=prm, device=torch.device("cpu"))
        train_data = torch.utils.data.DataLoader(
            torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                         transform=torchvision.transforms.Compose([
                                             torchvision.transforms.RandomHorizontalFlip(),
                                             torchvision.transforms.RandomCrop(32, padding=4),
                                             torchvision.transforms.ToTensor(),
                                             torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                                         ])),
            batch_size=64, shuffle=True, num_workers=2)
        return train(net, prm, train_data)
    except Exception as e:
        print(f"Training failed with error: {e}")
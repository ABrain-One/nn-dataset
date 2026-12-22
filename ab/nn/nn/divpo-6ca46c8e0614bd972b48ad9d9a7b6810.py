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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()


def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device
    return net.to(device)

def get_input_shape(dataset):
    # Handle CIFAR-10 (channels-first C x H x W) and similar shapes
    return (3, 32, 32) if len(dataset[0][0].shape) == 3 else (32, 32, 3)

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def train_dataset(dataset, net, prm):
    in_shape = get_input_shape(dataset)
    device = train_setup(net, prm)
    net(torch.zeros(in_shape).to(device))  # JIT compilation
    params_count = count_params(net)
    assert params_count <= 500000, f"Total params {params_count} exceed limit by {params_count - 500000}"
    return [((img.to(device), label) for img, label in dataset), net, prm]

def create_model(study_space, prm):
    in_shape = study_space.get('in_shape', (3, 32, 32))
    out_shape = (10,)  # 10 classes for CIFAR-10
    try:
        model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    except AssertionError as e:
        raise ValueError(f"Model config triggers assert: {e}")
    return model
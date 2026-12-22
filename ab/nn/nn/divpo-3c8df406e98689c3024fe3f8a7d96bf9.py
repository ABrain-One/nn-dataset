import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(self.channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_shape(in_shape):
    return isinstance(in_shape, torch.Tensor)

def get_unique_name():
    return 'TinyResNet'

def get_flops(in_shape):
    channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    input_size = (channels, 32, 32)
    model = Net(in_shape, torch.Size([10]), {'lr': 0.01, 'momentum': 0.9}, torch.device('cpu'))
    flops = torchvision.utils.flops_counter.get_model_complexity_info(model, input_size)
    return flops.total_macs

def prune_weights(m, percent):
    if isinstance(m, nn.Conv2d):
        c = m.weight.shape[0]
        k = m.weight.shape[-1]
        u = torch.unique(m.weight, sorted=True)[::-1]
        m.weight.data = torch.nn.Parameter(u[:int(c * (1 - percent))].view(c, -1, k, k).repeat(1, 3, 1, 1))

def train_and_get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    train_data = torch.utils.data.DataLoader(
        torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor()),
        batch_size=32, shuffle=True
    )
    model.train_setup(prm)
    for epoch in range(1):
        model.learn(train_data)
    prune_weights(model, 0.5)
    return model

def get_model(in_shape, out_shape, prm):
    return train_and_get_model(in_shape, out_shape, prm)
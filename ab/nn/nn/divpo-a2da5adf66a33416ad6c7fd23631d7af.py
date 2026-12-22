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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def get_workspace_size(self):
    return self.count_params()

def check_train_setup(self):
    assert hasattr(self, 'criteria'), 'Missing criteria'
    assert hasattr(self, 'optimizer'), 'Missing optimizer'
    assert len(self.criteria) == 1, 'Expected 1 criterion'

def learn(self, train_data):
    self.train_setup({})
    self.check_train_setup()
    self.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        self.optimizer.zero_grad()
        outputs = self(inputs)
        loss = self.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 3)
        self.optimizer.step()
    self.to('cpu')
    return self.parameters()

def get_input_size(self):
    return (3, 32, 32)

def get_output_size(self):
    return self.num_classes

def get_device(self):
    return self.device

def get_train_data(self):
    # Mock up some CIFAR-10 data (replace with real dataset loader)
    return torch.randn(4, 3, 32, 32), torch.randint(0, self.num_classes, (4,), dtype=torch.long)

def get_val_data(self):
    # Mock up some CIFAR-10 data (replace with real dataset loader)
    return torch.randn(4, 3, 32, 32), torch.randint(0, self.num_classes, (4,), dtype=torch.long)

def train_setup(self, prm):
    self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    self.in_channels = self.in_channels if len(self.in_channels) == 4 else 3
    self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
    self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
    self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
    self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
    self.classifier = nn.Sequential(
        nn.Dropout(p=prm.get('dropout', 0.5)),
        nn.Linear(128 * 6 * 6, 1024),
        nn.ReLU(inplace=True),
        nn.Linear(1024, self.num_classes)
    )

def train_setup_legacy(self, prm):
    self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
    self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
    self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
    self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
    self.classifier = nn.Sequential(
        nn.Dropout(p=prm.get('dropout', 0.5)),
        nn.Linear(128 * 6 * 6, 1024),
        nn.ReLU(inplace=True),
        nn.Linear(1024, self.num_classes)
    )

def train_setup_v2(self, prm):
    self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
    self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
    self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
    self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
    self.classifier = nn.Sequential(
        nn.Dropout(p=prm.get('dropout', 0.5)),
        nn.Linear(128 * 6 * 6, 1024),
        nn.ReLU(inplace=True),
        nn.Linear(1024, self.num_classes)
    )

def train_setup_v3(self, prm):
    self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
    self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
    self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
    self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
    self.classifier = nn.Sequential(
        nn.Dropout(p=prm.get('dropout', 0.5)),
        nn.Linear(128 * 6 * 6, 1024),
        nn.ReLU(inplace=True),
        nn.Linear(1024, self.num_classes)
    )
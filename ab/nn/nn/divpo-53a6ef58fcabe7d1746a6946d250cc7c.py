import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels * expansion, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm2d(out_channels * expansion)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels * expansion, out_channels, kernel_size=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, stride=2),
            Block(256, 512),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)
        
        self._create_optimizer(prm)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = self.optimizer

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def _create_optimizer(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )
    def get_num_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_shape(shape):
    assert len(shape) == 4, 'Channels-first input shape must be (C, H, W), but got: ' + str(shape)

def learn(model, train_data, prm):
    model.train_setup(prm)
    model.learn(train_data)

def train_setup(model, prm):
    model.train_setup(prm)

def select_model(in_shape, out_shape):
    check_shape(in_shape)
    class Net(nn.Module):  # Capture the whole class
        def __init__(self):
            super(Net, self).__init__()
            self.model = Net(in_shape, out_shape, prm={}, device=None)
            self.model.num_params = lambda: 500000
        def train_setup(self, prm):
            self.model = Net(in_shape, out_shape, prm, device=None)
        def forward(self, x):
            return self.model(x)
        def get_num_params(self):
            return self.model.get_num_params()
    obj = Net()
    obj.to(device='cpu')  # Forcing device to 'cpu'
    return obj

# Dummy prm to satisfy the requirement, as the final result depends on the model design
prm = {'lr': 0.01, 'momentum': 0.9}
device = 'cpu'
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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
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

    def summary(self):
        return str(self)

    def parameters(self):
        return self.classifier.parameters()

    def to(self, device):
        self.conv1 = self.conv1.to(device)
        self.bn1 = self.bn1.to(device)
        self.avgpool = self.avgpool.to(device)
        self.classifier = self.classifier.to(device)
        return self

    def eval(self):
        self._train = False
        self.conv1.eval()
        self.bn1.eval()
        self.avgpool.eval()
        self.classifier.eval()

    def __str__(self):
        return f'{self.__class__.__name__}({sum(p.numel() for p in self.parameters())})'

    def __repr__(self):
        return str(self)

    def __del__(self):
        if hasattr(self, 'conv1'):
            del self.conv1
        if hasattr(self, 'bn1'):
            del self.bn1
        if hasattr(self, 'avgpool'):
            del self.avgpool
        if hasattr(self, 'classifier'):
            del self.classifier
        if hasattr(self, 'criteria'):
            del self.criteria
        if hasattr(self, 'optimizer'):
            del self.optimizer
        if hasattr(self, '_train'):
            del self._train

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model_for_training(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    assert count_parameters(model) <= 500000, 'Total parameter count exceeds limit.'
    return model
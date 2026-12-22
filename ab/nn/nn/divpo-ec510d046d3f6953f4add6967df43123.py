import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def learn_rate(prm):
    return prm.get('lr', 0.01)

def momentum(prm):
    return prm.get('momentum', 0.9)

def dropout(prm):
    return prm.get('dropout', 0.2)

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_dropout(prm):
    return
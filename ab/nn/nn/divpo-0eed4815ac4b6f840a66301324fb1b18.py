import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, 3, 1, 1, bias=False)
        self.conv1 = nn.utils.spectral_norm(self.conv1)
        self.conv1 = nn.Sequential(self.conv1, nn.BatchNorm2d(32))
        self.conv1 = nn.Sequential(self.conv1, nn.LeakyReLU(0.1,inplace=True))
        self.maxpool = nn.MaxPool2d(2, 2, 0)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1, bias=False)
        self.conv2 = nn.utils.spectral_norm(self.conv2)
        self.conv2 = nn.Sequential(self.conv2, nn.BatchNorm2d(64))
        self.conv2 = nn.Sequential(self.conv2, nn.LeakyReLU(0.1,inplace=True))
        self.in_features = 64
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, out_shape[0]).to(self.device)
        self.device = device
        self.prm = prm
        self.criterion = nn.CrossEntropyLoss()
        self.learning_rate = self.prm.get('lr', 0.01)
        self.momentum = self.prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        # Move to device and create optimizer/criterion
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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
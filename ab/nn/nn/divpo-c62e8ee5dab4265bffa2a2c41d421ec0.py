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
        self.maxpool = nn.MaxPool2d(2, 2, 0)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1, bias=False)
        self.conv2 = nn.utils.spectral_norm(self.conv2)
        self.conv2 = nn.Sequential(self.conv2, nn.BatchNorm2d(64))
        self.conv3 = nn.Conv2d(64, 20, 3, 1, 1, bias=False)
        self.conv3 = nn.utils.spectral_norm(self.conv3)
        self.conv3 = nn.Sequential(self.conv3, nn.BatchNorm2d(20))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.maxpool = nn.MaxPool2d(2, stride=2)
        self.classifier = nn.Linear(20, out_shape[0])

        self.in_shape = in_shape
        self.out_shape = out_shape
        self.prm = prm
        self.device = device

        self.conv1 = self.conv1.to(self.device)
        self.conv2 = self.conv2.to(self.device)
        self.conv3 = self.conv3.to(self.device)
        self.classifier = self.classifier.to(self.device)

        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)

    def forward(self, x):
        x = self.maxpool(self.conv1(x))
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.avgpool(x)

        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=2.0)
            self.optimizer.step()
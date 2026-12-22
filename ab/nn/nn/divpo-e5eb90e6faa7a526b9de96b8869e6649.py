import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3,padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3,padding=1)
        self.conv3 = nn.Conv2d(32, 64//2, kernel_size=3,padding=1)
        self.conv4 = nn.Conv2d(64//2, 64, kernel_size=3,padding=1)
        self.conv4_bn=nn.BatchNorm2d(64)
        self.conv4_relu=nn.ReLU()
        self.conv4_dp=nn.Dropout(p=0.25)
        self.conv5 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv5_bn=nn.BatchNorm2d(64)
        self.conv5_relu=nn.ReLU()
        self.conv5_dp=nn.Dropout(p=0.25)
        self.pool2=nn.MaxPool2d(2,2)
        self.conv6 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv6_bn=nn.BatchNorm2d(128)
        self.conv6_relu=nn.ReLU()
        self.conv6_dp=nn.Dropout(p=0.25)
        self._config = prm
        self.classifier = nn.Linear(128, out_shape[0])
        self.drop = nn.Dropout(p=0.5)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.train_setup(prm)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool(x)
        x = self.conv3(x)
        x = self.conv4_dp(self.conv4_relu(self.conv4_bn(self.conv4(x))))
        x = self.conv5_dp(self.conv5_relu(self.conv5_bn(self.conv5(x))))
        x = self.pool2(x)
        x = self.conv6_dp(self.conv6_relu(self.conv6_bn(self.conv6(x))))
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
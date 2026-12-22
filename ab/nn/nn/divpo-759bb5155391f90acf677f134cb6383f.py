import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3,padding=1)
        self.conv1 = nn.Sequential(self.conv1,nn.ReLU(),nn.MaxPool2d(2),nn.Dropout(0.2))
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3,padding=1)
        self.conv2 = nn.Sequential(self.conv2,nn.ReLU(),nn.Dropout(0.2))
        self.conv3 = nn.Conv2d(64, 64,kernel_size=5,padding=1)
        self.conv3 = nn.Sequential(self.conv3,nn.ReLU(),nn.Dropout(0.2))
        self.pool = nn.Dropout2d(p=0.2)
        self.avg_pool = nn.AdaptiveAvgPool2d((7,7))
        self.classifier = nn.Linear(64 * 7 * 7, out_shape[0])

        self.learning_rate = prm.get('lr', 0.001)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.pool(x)
        x = self.avg_pool(x)
        x = x.reshape(x.size(0), -1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
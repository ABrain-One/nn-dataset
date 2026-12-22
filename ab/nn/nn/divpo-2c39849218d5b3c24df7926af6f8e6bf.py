import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1)
        self.gn1 = nn.GroupNorm(32, 32)
        self.act1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.stem2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, stride=1)
        self.gn2 = nn.GroupNorm(64, 64)
        self.act2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block1 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.gn3 = nn.GroupNorm(64, 64)
        self.act3 = nn.ReLU()
        self.block2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.gn4 = nn.GroupNorm(64, 64)
        self.act4 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.stem3 = nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=1)
        self.gn5 = nn.GroupNorm(128, 128)
        self.act5 = nn.ReLU()
        self.block3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.gn6 = nn.GroupNorm(128, 128)
        self.act6 = nn.ReLU()
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.block4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.gn7 = nn.GroupNorm(128, 128)
        self.act7 = nn.ReLU()
        self.block5 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.gn8 = nn.GroupNorm(128, 128)
        self.act8 = nn.ReLU()
        self.pool5 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.gn1(x)
        x = self.act1(x)
        x = self.pool1(x)
        x = self.stem2(x)
        x = self.gn2(x)
        x = self.act2(x)
        x = self.pool2(x)
        x = self.block1(x) + x
        x = self.gn3(x)
        x = self.act3(x)
        x = self.block2(x) + x
        x = self.gn4(x)
        x = self.act4(x)
        x = self.pool3(x)
        x = self.stem3(x)
        x = self.gn5(x)
        x = self.act5(x)
        x = self.block3(x) + x
        x = self.gn6(x)
        x = self.act6(x)
        x = self.block4(x) + x
        x = self.gn7(x)
        x = self.act7(x)
        x = self.block5(x) + x
        x = self.gn8(x)
        x = self.act8(x)
        x = self.pool5(x)
        x = nn.AdaptiveAvgPool2d((1, 1))(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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
            self.optimizer.step()
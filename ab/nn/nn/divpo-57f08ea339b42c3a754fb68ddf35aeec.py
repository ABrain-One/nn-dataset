import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, bias=False)  # increase channels
        self.bn1 = nn.BatchNorm2d(32)  # batch norm
        self.relu = nn.ReLU(inplace=True)  # relu activation
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)  # increase channels
        self.bn2 = nn.BatchNorm2d(64)  # batch norm
        self.relu = nn.ReLU(inplace=True)  # relu activation
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)  # increase channels
        self.bn3 = nn.BatchNorm2d(128)  # batch norm
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # adaptive avg pool
        self.classifier = nn.Linear(128, out_shape[0])  # classifier 128 -> 10
        self.relu = nn.ReLU(inplace=True)  # relu activation
        for m in self.modules():  # iter modules
            if isinstance(m, nn.Conv2d):  # conv2d
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')  # init weight
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):  # bn2d gn
                nn.init.constant_(m.weight, 1)  # init weight
                nn.init.constant_(m.bias, 0)  # init bias
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)  # cross entropy loss
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )  # sgd optimizer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
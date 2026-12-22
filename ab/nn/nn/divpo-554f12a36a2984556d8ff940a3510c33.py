import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1)
        self.conv1_bn = nn.BatchNorm2d(32)
        self.conv1_relu = nn.ReLU(inplace=True)
        self.conv1_maxpool = nn.MaxPool2d((2,2), stride=(2,2))
        self.conv2 = nn.Conv2d(32, 64, (3,3), stride=(1,1), padding=(1,1))
        self.conv2_bn = nn.BatchNorm2d(64)
        self.conv2_relu = nn.ReLU(inplace=True)
        self.conv2_maxpool = nn.MaxPool2d((2,2), stride=(2,2)) #(N,C,H,W)
        self.classifier = nn.Linear(64, out_shape[0])

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier_bn = nn.BatchNorm1d(out_shape[0])

        self.conv1_maxpool = self.conv1_maxpool
        self.conv2_maxpool = self.conv2_maxpool
        self.prm = prm
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1_maxpool(x)
        x = self.conv1_relu(self.conv1_bn(self.conv1(x)))
        x = self.conv2_maxpool(x)
        x = self.conv2_relu(self.conv2_bn(self.conv2(x)))
        x = self.avgpool(x)
        x = self.classifier_bn(self.classifier(x.squeeze(-1).squeeze(-1)))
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
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv1 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self._create_classifier(in_shape, out_shape)
        self.train_setup(prm);

    def _create_classifier(self, in_shape: tuple, out_shape: tuple):
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Linear(64, 8),
            nn.BatchNorm1d(8),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(8, out_shape[0]),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.maxpool(x)
        x = self._avgpool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def _avgpool(self, x):
        return torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))

    def train_setup(self, prm):
        self.to(self.device);
        self.criteria = (nn.CrossEntropyLoss().to(self.device),);
        self.optimizer = torch.optim.SGD(
            self.parameters(), lr=prm.get('lr', .01), momentum=prm.get('momentum', .9));
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, 1, gamma=.99);

    def learn(self, data: torch.utils.data.DataLoader):
        self.train();
        for [data, target] in data:
            data, target = data.to(self.device), target.to(self.device);
            self.optimizer.zero_grad();
            output = self.forward(data);
            loss = self.criteria[0](output, target);
            loss.backward();
            self.optimizer.step();
            self.scheduler.step();
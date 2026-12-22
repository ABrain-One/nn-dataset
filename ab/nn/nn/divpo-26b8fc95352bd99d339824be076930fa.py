import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(128, out_shape[0])
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.features = nn.Sequential(self.conv1, self.bn1, nn.ReLU(inplace=True),
                                       nn.Dropout(0.3), self.conv2, self.bn2, nn.ReLU(inplace=True),
                                       nn.MaxPool2d(2, 2), self.conv3, self.bn3, nn.ReLU(inplace=True),
                                       nn.MaxPool2d(2, 2))
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(2, 2, 0, return_indices=True)

        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        self.bn1.load_state_dict({'weight': nn.Parameter(torch.ones(32)), 'bias': nn.Parameter(torch.zeros(32)),
                                  'running_mean': nn.Parameter(torch.zeros(32)), 'running_var': nn.Parameter(torch.ones(32))})
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu')
        self.bn2.load_state_dict({'weight': nn.Parameter(torch.ones(64)), 'bias': nn.Parameter(torch.zeros(64)),
                                  'running_mean': nn.Parameter(torch.zeros(64)), 'running_var': nn.Parameter(torch.ones(64))})
        nn.init.kaiming_normal_(self.conv3.weight, mode='fan_out', nonlinearity='relu')
        self.bn3.load_state_dict({'weight': nn.Parameter(torch.ones(128)), 'bias': nn.Parameter(torch.zeros(128)),
                                  'running_mean': nn.Parameter(torch.zeros(128)), 'running_var': nn.Parameter(torch.ones(128))})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x, idx = self.maxpool(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x, idx = self.maxpool(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x, idx = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm: dict):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data: torch.utils.data.DataLoader):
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
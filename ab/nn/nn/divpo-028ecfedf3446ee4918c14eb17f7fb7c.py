import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.model = nn.Sequential(
            nn.Conv2d(in_shape[1], 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=2, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64*6*6, 128, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(128, 100, bias=False),
        )

        self.criteria = (
            nn.CrossEntropyLoss().to(self.device),
        )
        self.optimizer = self.configure_optimizer(
            prm,
            self.parameters(),
            **{'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}
        )

    def learn(self, data: torch.Tensor) -> None:
        self.train()
        for inputs, labels in data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

    def add(self, m: nn.Module) -> None:
        self.model.add_module('4', m)

    def configure_optimizer(self, prm, params, lr, momentum) -> torch.optim.SGD:
        return torch.optim.SGD(params, lr=lr, momentum=momentum)

    def train_setup(self, prm):
        self.to(self.device)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = prm.get('momentum', 0.9)

        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        x = self.model(x)
        return x

    def learn(self, data: torch.Tensor) -> None:
        self.train()
        for inputs, labels in data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()
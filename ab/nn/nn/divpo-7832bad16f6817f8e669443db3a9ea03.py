import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.model = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, 10)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.to(device); self.criteria = nn.CrossEntropyLoss()
        self.optimizer = lambda: torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.avgpool(self.model(self.conv(x))).flatten(1))

    def train_setup(self, prm):
        self.optimizer = self.optimizer(); self.criteria = self.criteria.to(self.conv.weight.device)
    def learn(self, train_data):
        for data, target in train_data:
            if isinstance(data, list) or isinstance(data, tuple): data = data[0]
            self.optimizer.zero_grad(); output = self(data.to(self.conv.weight.device, non_blocking=True))
            loss = self.criteria(output, target.to(self.conv.weight.device))
            loss.backward(); nn.utils.clip_grad_norm_(self.parameters(), 3); self.optimizer.step()
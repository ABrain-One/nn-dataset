import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.stem = self._make_layers(prm.get('layers', '8l'))
        self.classifier = nn.Linear(8, self.num_classes)

    def _make_layers(self, layers):
        layers_def = []
        for layer in layers.split('_'):
            num_units = int(layer[0])
            kernel_size = 3
            layers_def += [nn.Conv2d(self.in_channels, num_units, kernel_size, padding=1),
                           nn.BatchNorm2d(num_units),
                           nn.ReLU(inplace=True)]
            self.in_channels = num_units
        layers_def += [nn.AvgPool2d(8, stride=2)]
        return nn.Sequential(*layers_def)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = torch.mean(x, dim=(2, 3))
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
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
        
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.body = self._make_body(64, [64, 128, 256, 512], [8, 3, 3, 2])
        self.classifier = nn.Linear(512, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def _make_body(self, in_channels, out_channels, strides):
        layers = []
        for oc, s in zip(out_channels, strides):
            layers += [
                nn.MaxPool2d(2) if s > 1 else nn.Identity(),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, oc, kernel_size=3, padding=1),
            ]
            in_channels = oc
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
        x = self.classifier(x.mean((2, 3)))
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()
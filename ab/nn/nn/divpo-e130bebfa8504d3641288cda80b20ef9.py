import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = int(out_shape[0])
        self._build_layers(prm)

    def _build_layers(self, prm):
        modules = []
        modules.append(nn.Conv2d(self.in_channels, 64, kernel_size=3, padding=1))
        modules.append(nn.ReLU())
        modules.append(nn.BatchNorm2d(64))
        modules.append(nn.MaxPool2d(kernel_size=2, stride=2))

        modules.append(nn.Conv2d(64, 128, kernel_size=3, padding=1))
        modules.append(nn.ReLU())
        modules.append(nn.BatchNorm2d(128))
        modules.append(nn.MaxPool2d(kernel_size=2, stride=2))

        modules.append(nn.Conv2d(128, 256, kernel_size=3, padding=1))
        modules.append(nn.ReLU())
        modules.append(nn.BatchNorm2d(256))
        modules.append(nn.MaxPool2d(kernel_size=2, stride=2))

        modules.append(nn.Conv2d(256, 512, kernel_size=3, padding=1))
        modules.append(nn.ReLU())
        modules.append(nn.BatchNorm2d(512))
        modules.append(nn.MaxPool2d(kernel_size=2, stride=2))

        modules.append(nn.AdaptiveAvgPool2d((1, 1)))
        modules.append(nn.Flatten())
        modules.append(nn.Linear(512, self.num_classes))

        self.features = nn.Sequential(*modules)

    def forward(self, x):
        return self.features(x)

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
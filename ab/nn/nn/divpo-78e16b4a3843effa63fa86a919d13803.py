import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple[int, int, int, int], out_shape: tuple[int], prm: dict, device: torch.device):
        super().__init__()
        self.device = device
        self.first_conv_in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Conv2d(self.first_conv_in_channels, 32, kernel_size=3, padding=1)
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(2),
            self._make_layer(32, 64, kernel_size=3, padding=1, momentum=prm['momentum'], num_poolings=1),
            nn.MaxPool2d(2),
            self._make_layer(64, 128, kernel_size=3, padding=1, momentum=prm['momentum'], num_poolings=1),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Linear(128, num_classes)

    def _make_layer(self, in_channels: int, out_channels: int, kernel_size: int, padding: int, momentum: float, num_poolings: int) -> nn.Sequential:
        layer = nn.Sequential()
        layer.append(nn.LazyBatchNorm2d(momentum=momentum))
        layer.append(nn.ReLU(inplace=True))
        layer.append(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding))
        for _ in range(num_poolings):
            layer.append(nn.MaxPool2d(2))
        return layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.feature_extractor(x)
        return self.classifier(x.mean((2, 3)))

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
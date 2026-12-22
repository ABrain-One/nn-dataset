import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])

        self.optimizer = None
        self.criteria = None
        self._configure_learning_rate(prm.get('lr', 0.01))

        self._size = None

        self._flat_size = None
        self._layers = nn.Sequential(
            self.conv1,
            self.relu,
            self.maxpool,
            self.layer1,
            self.maxpool,
            self.layer2,
            self.maxpool,
            self.layer3,
            self.avgpool,
            nn.Flatten(),
            self.classifier,
        )

    def _configure_learning_rate(self, lr: float):
        self.optimizer = torch.optim.SGD(
            self.parameters(), lr=lr, momentum=0.9)
        self.criteria = nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def train_setup(self, prm):
        self.to(self.device)
        self._configure_learning_rate(prm.get('lr', 0.01))

    def forward(self, x):
        return self._layers(x)

    def get_penalty(self):
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total_params - 500000

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def _create_stem(self, in_shape: tuple):
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        return nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def _create_blocks(self, in_channels: int):
        layers = []
        for _ in range(3):
            layers += [
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True)
            ]
        return nn.Sequential(*layers)

    def _create_resblocks(self, in_channels: int):
        layers = []
        for _ in range(3):
            layers += [
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True)
            ]
        return nn.Sequential(*layers)

    def _create_pool(self):
        return nn.AdaptiveAvgPool2d((6, 6))

    def _create_classifier(self, in_features: int, num_classes: int):
        return nn.Linear(in_features, num_classes)

    def get_loss_func(self):
        return nn.CrossEntropyLoss()

    def get_input_size(self):
        return 32

    def get_out_shape(self):
        return (16, 6, 6)
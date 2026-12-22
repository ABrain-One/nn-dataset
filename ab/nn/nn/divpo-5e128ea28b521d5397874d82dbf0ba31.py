import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adhere to the given input shape convention
        num_classes = out_shape[0]
        self.in_channels = in_channels
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self):
        return self.learning_rate

    def get_momentum(self):
        return self.momentum

    def get_input_resolution(self):
        # Match the input resolution to CIFAR-10 (32x32)
        # Use self.in_channels to ensure input channels match the dataset
        return (32, 32) if self.in_channels == 3 else (32, 32, 1)

    def get_output_units(self):
        return self.classifier[-1].in_features

    def get_hyperparameters(self):
        return {'lr': self.learning_rate, 'momentum': self.momentum}

    def get_structure(self):
        return [('conv', 32, (3, 3), 1, (1, 1), self.in_channels, 16, 'relu'),
                ('maxpool', (2, 2), 2),
                ('conv', 16, (3, 3), 1, (1, 1), 16, 32, 'relu'),
                ('maxpool', (2, 2), 2),
                ('adaptive_avgpool', (6, 6)),
                ('dropout', 0.5),
                ('linear', 384, 512, 'relu'),
                ('linear', 512, self.get_output_units(), None)]
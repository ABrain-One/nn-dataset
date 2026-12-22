import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[1]
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(3, stride=2, padding=1),
            self._make_block(64, 64, 3, 1),
            nn.MaxPool2d(2),
            self._make_block(64, 128, 3, 1),
            nn.MaxPool2d(2),
            self._make_block(128, 256, 3, 1),
            nn.MaxPool2d(2),
            self._make_block(256, 512, 3, 1),
            nn.MaxPool2d(2),
            self._make_block(512, 512, 3, 1),
        )
        self.classifier = nn.Linear(512, num_classes)
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def _make_block(self, in_channels, out_channels, kernel_size, padding):
        block = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self._initialize_weights(block)
        return block

    def _initialize_weights(self, module):
        for name, param in module.named_parameters():
            if name.startswith('conv'):
                nn.init.kaiming_normal_(param.weight, mode='fan_out', nonlinearity='relu')
                if param.bias is not None:
                    nn.init.constant_(param.bias, 0)
            elif name.startswith('fc'):
                nn.init.normal_(param.weight, 0, 0.01)
                nn.init.constant_(param.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((7, 7))(x)
        x = x.mean((2, 3))
        return self.classifier(x)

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
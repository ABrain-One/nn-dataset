import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def _conv_bn_relu(in_channels, out_channels, kernel_size, stride=1, padding=0):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU6(inplace=True)
    )

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            _conv_bn_relu(in_channels, 32, 3, padding=1),
            nn.MaxPool2d(2, 2),
            _conv_bn_relu(32, 64, 3, padding=1),
            nn.MaxPool2d(2, 2),
            _conv_bn_relu(64, 128, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Dropout(p=prm.get('dropout', 0.2))
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

# Make sure to use the correct channel ordering (C, H, W) for the provided images
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = int(out_shape[0])
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes, bias=False)
        nn.init.kaiming_normal_(self.classifier.weight, mode='fan_out', nonlinearity='relu')
        self.to(self.device)

    def build_features(self):
        layers = []
        self._first_stage_output_size = 32
        self._first_stage_output_channels = 64
        layers += [
            nn.Conv2d(self.in_channels,
                      self._first_stage_output_channels,
                      kernel_size=3,
                      stride=1,
                      padding=1, bias=False),
            nn.BatchNorm2d(self._first_stage_output_channels),
            nn.ReLU(inplace=True)
        ]
        self._last_channels = self._first_stage_output_channels
        self._image_size = self._first_stage_output_size
        self._image_size //= 2
        self._last_channels *= 2
        layers, self._image_size, self._last_channels = self._add_stage(
            layers, 64, 128, 3, 2)
        self._last_channels *= 2
        layers, self._image_size, self._last_channels = self._add_stage(
            layers, 128, 256, 3, 2)
        self._last_channels *= 2
        layers, self._image_size, self._last_channels = self._add_stage(
            layers, 256, 512, 3, 2)
        return nn.Sequential(*layers)

    def _add_stage(self, layers, in_channels, out_channels, kernel_size, stride):
        layers += [
            nn.Conv2d(in_channels, out_channels,
                      kernel_size, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        self._last_channels = out_channels
        self._image_size //= 2
        return layers, self._image_size, self._last_channels

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.image_size = (32, 32)
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.001)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout_rate = 0.3
        self.channels = [32, 64, 128]
        self.kernel_sizes = [3, 3, 3]
        self.strides = [1, 2, 2]
        self.paddings = [1, 1, 1]
        self.pooling_size = (2, 2)
        self.pooling_stride = (2, 2)
        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(self.channels[-1] * 6 * 6, self.num_classes)

    def build_features(self):
        layers = []
        in_channels = self.in_channels
        for i in range(3):
            layers.append(
                nn.Conv2d(
                    in_channels,
                    self.channels[i],
                    kernel_size=self.kernel_sizes[i],
                    stride=self.strides[i],
                    padding=self.paddings[i],
                )
            )
            layers.append(nn.BatchNorm2d(self.channels[i]))
            layers.append(nn.ReLU(inplace=True))
            in_channels = self.channels[i]
        layers.append(nn.MaxPool2d(self.pooling_size, stride=self.pooling_stride))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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
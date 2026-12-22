import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            # Use in_channels*expansion for hidden_channels to meet the parameter limit
            nn.Conv2d(in_channels, in_channels*expansion, kernel_size=1),
            nn.BatchNorm2d(in_channels*expansion),
            nn.ReLU6(inplace=True),
            
            # Use in_channels*expansion for hidden_channels to meet the parameter limit
            nn.Conv2d(in_channels*expansion, in_channels*expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels*expansion),
            nn.BatchNorm2d(in_channels*expansion),
            nn.ReLU6(inplace=True),
            
            nn.Conv2d(in_channels*expansion, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.bottleneck(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        reduced_channels = 32
        # Use in_channels <= 32 for the first conv to meet the parameter limit
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, reduced_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU6(inplace=True),
            
            # Apply a Block or a chain of Blocks to meet the parameter limit
            # Block(reduced_channels, reduced_channels, stride=1),
            # Block(reduced_channels, reduced_channels, stride=2),
            
            # Use reduced_channels for the first layer's output channels to meet the parameter limit
            nn.Conv2d(reduced_channels, reduced_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(reduced_channels),
            nn.ReLU6(inplace=True),
            
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # Use 64 <= out_channels <= 128 for the next block to meet the parameter limit
        self.layer1 = self._make_layer(reduced_channels, 64, 8, stride=1)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)
        self.layer4 = self._make_layer(256, 256, 3, stride=1)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self._init_weights_custom()

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [Block(in_channels, out_channels, stride=stride)]
        for _ in range(blocks - 1):
            layers.append(Block(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def _init_weights_custom(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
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
            self.optimizer.step()
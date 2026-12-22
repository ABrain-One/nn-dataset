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
        
        # First convolutional layer
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.bn = nn.BatchNorm2d(32)
        self.maxpool = nn.MaxPool2d(2, 2)
        
        # Bottleneck block 1
        self.block1 = self._make_block(32, 32, 1)
        
        # Transition 1
        self.transition1 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu1 = nn.ReLU()
        
        # Bottleneck block 2
        self.block2 = self._make_block(64, 64, 2)
        
        # Transition 2
        self.transition2 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.relu2 = nn.ReLU()
        
        # Bottleneck block 3
        self.block3 = self._make_block(128, 128, 2)
        
        # Transition 3
        self.transition3 = nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.relu3 = nn.ReLU()
        
        # Bottleneck block 4
        self.block4 = self._make_block(256, 256, 2)
        
        # Last convolutional layer
        self.conv_last = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bn_last = nn.BatchNorm2d(512)
        self.relu_last = nn.ReLU()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

    def _make_block(self, out_channels, channels, num_blocks):
        layers = []
        for _ in range(num_blocks):
            layers.append(nn.Sequential(
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
                nn.Conv2d(channels, out_channels, kernel_size=1)
            ))
            channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.relu(x)
        x = self.bn(x)
        x = self.maxpool(x)
        
        x = self.block1(x) + x
        
        x = self.transition1(x)
        x = self.relu1(x)
        x = self.bn1(x)
        
        x = self.block2(x) + x
        
        x = self.transition2(x)
        x = self.relu2(x)
        x = self.bn2(x)
        
        x = self.block3(x) + x
        
        x = self.transition3(x)
        x = self.relu3(x)
        x = self.bn3(x)
        
        x = self.block4(x) + x
        
        x = self.conv_last(x)
        x = self.relu_last(x)
        x = self.bn_last(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()
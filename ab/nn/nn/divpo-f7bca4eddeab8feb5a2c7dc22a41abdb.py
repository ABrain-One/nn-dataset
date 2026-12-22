import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        # Feature extractor
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Varying number of middle blocks
        self.middle_blocks = nn.Sequential(
            *self._make_block(64, 64, 2),
            *self._make_block(64, 128, 2),
            *self._make_block(128, 256, 2),
        )
        
        # Final convolution before classifier
        self.final_conv = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.bn_final = nn.BatchNorm2d(128)
        self.relu_final = nn.ReLU(inplace=True)
        
        # Classifier
        self.classifier = nn.Linear(128, self.num_classes)
        
        # Initialize weights
        self._initialize_weights()

    def _make_block(self, in_channels: int, out_channels: int, num_blocks: int) -> nn.ModuleList:
        block = nn.ModuleList()
        for i in range(num_blocks):
            block.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            block.append(nn.BatchNorm2d(out_channels))
            block.append(nn.ReLU(inplace=True))
            if i == 0:
                block.append(nn.MaxPool2d(kernel_size=1, stride=1, padding=0))
            else:
                block.append(nn.Identity())
            in_channels = out_channels
        return block

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.middle_blocks(x)
        x = self.final_conv(x)
        x = self.bn_final(x)
        x = self.relu_final(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=prm.get('weight_decay', 0.0),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()
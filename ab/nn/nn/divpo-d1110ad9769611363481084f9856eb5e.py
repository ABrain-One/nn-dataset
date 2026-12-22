import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        
        # Feature extractor
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        
        # Varying number of middle blocks
        self.middle_blocks = nn.Sequential(
            *self._make_block(64, 64, 3, 1),
            *self._make_block(64, 64, 3, 1),
            *self._make_block(64, 128, 3, 2),
            *self._make_block(128, 128, 3, 1),
            *self._make_block(128, 256, 3, 2),
            *self._make_block(256, 256, 3, 1),
        )
        
        # Classifier
        self.classifier = nn.Linear(256, self.num_classes)
        
        # Initialization
        self._initialize_weights()

    def _make_block(self, in_channels: int, out_channels: int, kernel_size: int, stride: int) -> list:
        """Creates a block of convolutional layers."""
        block = []
        if stride != 1 or in_channels != out_channels:
            block.append(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False))
            block.append(nn.BatchNorm2d(out_channels))
            
        block.append(nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=1, bias=False))
        block.append(nn.BatchNorm2d(out_channels))
        block.append(nn.ReLU(inplace=True))
        
        block.append(nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, stride=1, padding=1, bias=False))
        block.append(nn.BatchNorm2d(out_channels))
        block.append(nn.ReLU(inplace=True))
        
        return block

    def _initialize_weights(self):
        """Initializes network weights."""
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
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm: dict):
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
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()
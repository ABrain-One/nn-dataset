import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Ensure correct handling of in_shape format
        num_classes = int(out_shape[0])
        
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_relu = nn.ReLU(inplace=True)
        self.feature_extractor = nn.Sequential(
            nn.MaxPool2d(2),  # 32x32 -> 16x16
            self._make_block(32, 64, 8, 2),  # 16x16 -> 8x8
            nn.MaxPool2d(2),  # 8x8 -> 4x4
            self._make_block(64, 128, 3, 1)  # 4x4 -> 4x4
        )
        self.classifier = nn.Linear(128, num_classes)

    def _make_block(self, in_channels, out_channels, num_blocks, stride):
        block = []
        block.append(nn.MaxPool2d(stride) if stride != 1 else nn.Identity())
        for _ in range(num_blocks):
            block.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
            block.append(nn.BatchNorm2d(out_channels))
            block.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*block)

    def forward(self, x):
        x = self.stem(x)
        x = self.stem_bn(x)
        x = self.stem_relu(x)
        x = self.feature_extractor(x)
        x = nn.AdaptiveAvgPool2d((1, 1))(x)  # Global average pooling
        x = x.view(x.size(0), -1)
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
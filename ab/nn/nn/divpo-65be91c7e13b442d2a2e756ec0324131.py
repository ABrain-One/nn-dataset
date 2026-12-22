import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1),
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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            Block(256, 256, stride=2)
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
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

# Edge-friendly architecture inspired by EfficientNet-lite
# Use blockwise reductions and expand channels for fast and small inference.
# Start/end/branch blocks: (conv1_2_3x3/2_reduce, conv1_2_3x3/2_expand)
# Layer pattern (3-4-64, repeat 2x (3-64-3-64), 3-32-3-32, 3-16-3-16, 3-32-3-32, 3-64-3-64):
#   |- conv1_2_3x3/2_reduce (3_reduce/2_expand, stride=2)
#   |- conv1_2_3x3/2_expand (3_expand/2_expand, stride=1)
#   |- block1: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- conv3_32_3_32 (3_32/2_32, stride=1)
#   |    |- block2: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |    |- block3: conv3_32_3_32 (3_32/2_32, stride=1)
#   |- block2: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block3: conv3_32_3_32 (3_32/2_32, stride=1)
#   |- block3: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block4: conv3_16_3_16 (3_16/2_16, stride=1)
#   |- block4: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block5: conv3_32_3_32 (3_32/2_32, stride=1)
#   |- block5: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block6: conv3_64_3_64 (3_64/2_64, stride=1)
#   |- block6: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block7: conv3_32_3_32 (3_32/2_32, stride=1)
#   |- block7: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block8: conv3_64_3_64 (3_64/2_64, stride=1)
#   |- block8: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block9: conv3_64_3_64 (3_64/2_64, stride=1)
#   |- block9: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block10: conv3_32_3_32 (3_32/2_32, stride=1)
#   |- block10: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block11: conv3_64_3_64 (3_64/2_64, stride=1)
#   |- block11: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block12: conv3_32_3_32 (3_32/2_32, stride=1)
#   |- block12: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block13: conv3_16_3_16 (3_16/2_16, stride=1)
#   |- block13: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block14: conv3_32_3_32 (3_32/2_32, stride=1)
#   |- block14: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block15: conv3_64_3_64 (3_64/2_64, stride=1)
#   |- block15: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block16: conv3_32_3_32 (3_32/2_32, stride=1)
#   |- block16: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block17: conv3_64_3_64 (3_64/2_64, stride=1)
#   |- block17: conv3_reduce (3_reduce/2_expand, stride=1)
#   |    |- block18: conv3_64_3_64 (3_64/2_64, stride=1)
#   |- block18: conv3_reduce (
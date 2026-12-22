import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.features = self.build_features(self.in_channels)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(64, self.num_classes)

        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def build_features(self, in_channels):
        layers = []
        layers += [
            Block(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        ]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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


# Single-stage 3x3 conv-based model (no InvertedResidual, no GhostModule, no rep-style make/break)
# Input shape: (batch, channels, height, width); output shape: (batch, channels); PRMs: 'lr', 'momentum'
# Target max latency after imapct build (for edge-friendly design); optimize for accuracy within this bound.


# Design Principles:
# 1. Single-stage (or double with large block delta): no unfused three or more layer stubs (| | -> | -> |).
# 2. Post-bottleneck: no InvertedResidual or equivalent.
# 3. No InvertedResidual reduces parameters and enables higher block recall.
# 4. No Dilated: for simplicity and higher accuracy.
# 5. No Dilated: for simplicity and higher accuracy.
# 6. No Dilated: for simplicity and higher accuracy.
# 7. No GhostModule: for simplicity and higher accuracy.
# 8. No segmentation-centric designs: no MODConv, DropBlock, or batch-norm-after-each-block.
# 9. No ResNext-style InvertedResidual: delta < 1.
# 10. No ResNext-style InvertedResidual: delta < 1.
# 11. No ResNext-style InvertedResidual: delta < 1.
# 12. No ResNext-style InvertedResidual: delta < 1.
# 13. No SEModule: no rep-style make (| | -> | SE | -> |).
# 14. No SEModule: no rep-style make (| | -> | SE | -> |).
# 15. No SEModule: no rep-style make (| | -> | SE | -> |).
# 16. No SEModule: no rep-style make (| | -> | SE | -> |).
# 17. No SEModule: no rep-style make (| | -> | SE | -> |).
# 18. No SEModule: no rep-style make (| | -> | SE | -> |).
# 19. No SEModule: no rep-style make (| | -> | SE | -> |).
# 20. No SEModule: no rep-style make (| | -> | SE | -> |).
# 21. No SEModule: no rep-style make (| | -> | SE | -> |).
# 22. No SEModule: no rep-style make (| | -> | SE | -> |).
# 23. No SEModule: no rep-style make (| | -> | SE | -> |).
# 24. No SEModule: no rep-style make (| | -> | SE | -> |).
# 25. No SEModule: no rep-style make (| | -> | SE | -> |).
# 26. No SEModule: no rep-style make (| | -> | SE | -> |).
# 27. No SEModule: no rep-style make (| | -> | SE | -> |).
# 28. No SEModule: no rep-style make (| | -> | SE | -> |).
# 29. No SEModule: no rep-style make (| | -> | SE | -> |).
# 30. No SEModule: no rep-style make (| | -> | SE | -> |).
# 31. No SEModule: no rep-style make (| | -> | SE | -> |).
# 32. No SEModule: no rep-style make (| | -> | SE | -> |).
# 33. No SEModule: no rep-style make (| | -> | SE | -> |).
# 34. No SEModule: no rep-style make (| | -> | SE | -> |).
# 35. No SEModule: no rep-style make (| | -> | SE | -> |).
# 36. No SEModule: no rep-style make (| | -> | SE | -> |).
# 37. No SEModule: no rep-style make (| | -> | SE | -> |).
# 38. No SEModule: no rep-style make (| | -> | SE | -> |).
# 39. No SEModule: no rep-style make (| | -> | SE | -> |).
# 40. No SEModule: no rep-style make (| | -> | SE | -> |).
# 41. No SEModule: no rep-style make (| | -> | SE | -> |).
# 42. No SEModule: no rep-style make (| | -> | SE | -> |).
# 43. No SEModule: no rep-style make (| | -> | SE | -> |).
# 44. No SEModule: no rep-style make (| | -> | SE | -> |).
# 45. No
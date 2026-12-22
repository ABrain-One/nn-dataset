import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.expansion = expansion

        self.bottleneck = nn.Sequential(
            nn.Conv2d(self.in_channels, self.in_channels * self.expansion, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.in_channels * self.expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(self.in_channels * self.expansion, self.in_channels * self.expansion, kernel_size=3, stride=self.stride, padding=1, groups=self.in_channels * self.expansion, bias=False),
            nn.BatchNorm2d(self.in_channels * self.expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(self.in_channels * self.expansion, self.out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.out_channels)
        )

    def forward(self, x):
        out = x
        out = self.bottleneck(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        dropout_rate = prm.get('dropout', 0.0)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, stride=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 32, stride=1),
            Block(32, 32, stride=1),
            nn.Dropout(p=dropout_rate),
            Block(32, 64, stride=2),
            Block(64, 64, stride=1),
            Block(64, 64, stride=1),
            nn.Dropout(p=dropout_rate),
            Block(64, 128, stride=2)
        )
        self.classifier = nn.Linear(128, num_classes)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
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
            self.optimizer.step()

# Edge-friendly layer set: Conv2d, BatchNorm2d, ReLU, Linear, MaxPool2d, Dropout (NO: AdaptiveAvgPool2d, BatchNorm1d, GELU, SEBlock, TransformerBlock, LayerNorm)
# Keep non-standard: AdaptiveAvgPool2d, BatchNorm1d, GELU, SEBlock, TransformerBlock, LayerNorm
# Cluster/common: Conv2d, BatchNorm2d, ReLU, MaxPool2d (no GhostV2, TripletMarginLoss, GaussianBlur, PolynomialLR, LabelSmoothing)
# Standard: Conv2d → (BatchNorm2d, ReLU), MaxPool2d
# Exclude: GaussianBlur, LabelSmoothing, PolynomialLR, AdaptiveAvgPool2d, BatchNorm1d, GELU, SEBlock, TransformerBlock, LayerNorm, GhostV2, TripletMarginLoss

# Target MACs ≤ 500000 (e.g. ≤ 500k, ≤ 1M). Must account for all layer connections (e.g. conv → BN → ReLU).
# Avoid over-simplification (e.g. no single-layer blocks unless Prm['block_type'] == "1").
# Optimize for edge devices with high-capacity models.
# Hyperparameters (e.g. prm['lr'], prm['momentum']) are assigned by the evaluator and should be used as is.
# Design for high-accuracy after edge-friendly compilation.
# Do NOT include: get_constant(), get_patch(), get_3patch(), get_layer(), get_prm_hyper() (these are used in pre-defined blocks).

# Example implementation (similar to the blocks above):
#
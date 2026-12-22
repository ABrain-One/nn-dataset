import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = in_channels * expand_ratio
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.block(x)
        else:
            return self.block(x)

class MobileNetV3(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(MobileNetV3, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        # EfficientNet-style block
        def efficient_block(input_channels, output_channels, depthwise, stride):
            layers = []
            for i in range(depthwise):
                layers.append(InvertedResidual(input_channels if i == 0 else output_channels, output_channels, stride if i == 0 else 1, 2))
            return nn.Sequential(*layers)
        
        self.blocks = nn.Sequential(
            efficient_block(16, 16, 1, 1),
            efficient_block(16, 24, 2, 2),
            efficient_block(24, 24, 2, 1),
            efficient_block(24, 40, 3, 2),
            efficient_block(40, 40, 3, 1),
            efficient_block(40, 80, 3, 2),
            efficient_block(80, 80, 3, 1),
            efficient_block(80, 112, 3, 1),
            efficient_block(112, 112, 4, 1),
            efficient_block(112, 160, 3, 1),
            efficient_block(160, 160, 5, 2),
            efficient_block(160, 240, 3, 1),
            efficient_block(240, 240, 6, 1),
            efficient_block(240, 320, 3, 1)
        )
        
        self.conv = nn.Conv2d(320, 1280, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(1280)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.conv(x)
        x = self.bn(x)
        x = self.global_pool(x)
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

class Net(MobileNetV3):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__(in_shape, out_shape, prm, device)

    def train_setup(self, prm):
        # Use prm['dropout'] if you add it
        super().train_setup(prm)

    # Edge-friendly latency tuning (one of these for each stage)
    # • Remove/reduce operations (e.g., self.blocks only has 1–3 blocks)
    # • Replace or reduce layer sizes (e.g., < 160 -> 128, 1280 -> 640)
    # • Replace or fewer blocks (e.g., < 5, 5–7, 7–9, 9–11)
    # • Use in-place ops like x.mul_((1.0 - self.drop) or if (self.training):
    # • Use pack_padded_sequence for variable lengths or if len(indices) > 200:
    # • Use torch.jit.trace for inputs of (B, 1, 28, 28) or (B, 2, 36, 36)
    # • Use torch.max(..., dim=1)[1] for argmax or if self.pad == 1:
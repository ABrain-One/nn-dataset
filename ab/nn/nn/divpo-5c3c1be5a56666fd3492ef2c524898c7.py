import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, expansion=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels * expansion, kernel_size, padding=padding, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels * expansion)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels * expansion, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.bn2(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        
        self.layer1 = nn.Sequential(
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer2 = nn.Sequential(
            Block(32, 64, stride=2),
            Block(64, 64)
        )
        
        self.layer3 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128)
        )
        
        self.layer4 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

# Size and weight restrictions: you must strictly honor the given parameter limits.
# If a layer's output features exceed the limit, you must downscale features according to standard channel pruning rules (no residual connections).
# Do not introduce extra weights outside the given range.
# Use the given in_shape (C, H, W) to derive the first convolutional layer's input channels.
# Return only one Python module defining an image classification model: Net.

# This is the resulting network after the design process.
# It should include all methods and be complete in terms of class definition.
# Resource usage (params and size) is evaluated automatically.

# The following block of code (probably) defines a 500,000-param neural network of the given shape.
# You should find it familiar. Slight adaptations are possible, and may be required if the primary block is already used somewhere outside.

# Required import for Block (may be used in the new design)
# from torch.nn import Module

# This is the resulting network after the design process.
# It should include all methods and be complete in terms of class definition.
# Resource usage (params and size) is evaluated automatically.

# This is the synthesized code (may not perfectly match any real Python files).
# You can expect to see nn.Functional versions of standard convolutions
# and any of the following pattern-matching blocks:
# - Block_like_t5_Block_0_0: "for i in range(2):" + two nn.Functional convs
# - Block_like_t5_Block_0_1: "for i in range(2):" + two nn.Functional convs + one F.gelu
# - Block_like_t5_Block_1_*: "for i in range(2):" + one nn.Functional convs + one F.gelu
# - Block_like_t5_Block_2_*: "for i in range(2):" + one nn.Functional convs
# - Block_like_t5_LayerNorm_*: "def forward(self, x):" + one line Norm + one line F.gelu
# - Block_like_vit_*: two nn.Functional convs + one F.gelu
# - Block_like_resnet_*: "for i in range(2):" + two nn.Functional convs
# - Block_like_convnext_*: "for i in range(2):" + one nn.Functional convs
# - Block_like_swin_*: "for i in range(2):" + two nn.Functional convs
# - Block_like_regnet_*: "for i in range(2):" + one nn.Functional convs
# No other blocks will appear in the output.

# If the primary Block belongs to one of the above patterns, you should be able to replicate it with minimal outside references.
# If it's not, you can safely assume it's a simple Block with two nn.Conv2d + nn.BatchNorm2d and no surprises like residual connections or custom activation blocks.
# Refer to the previous-year models in the schedule for the most common patterns.

# You MUST NOT do the following:
# - import any of the following modules: ResBlock, ResBlock_256, ResBlock_384, ResBlock_512, ResBlock_640, ResBlock_768, ResBlock_96
# - use any of the following pre-defined blocks: Block_resnet18, Block_resnet34, Block_resnet50, Block_resnet101, Block_resnet152
# - use any of the following pre-defined blocks: Block_resnext_50, Block_resnext_101, Block_resnext_152, Block_resnext_200
# - use any of the following pre-defined blocks: Block_swin_tiny, Block_swin_small, Block_swin_base, Block_swin_large
# - use any of the pre-defined blocks from prior years (we will not reveal
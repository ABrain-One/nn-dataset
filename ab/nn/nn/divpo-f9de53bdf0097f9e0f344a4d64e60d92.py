import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, padding=1),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            Block(128, 128),
            Block(128, 128)
        )
        self.layer2 = nn.Sequential(
            Block(128, 256, stride=2),
            Block(256, 256)
        )
        self.layer3 = nn.Sequential(
            Block(256, 512, stride=2),
            Block(512, 512)
        )
        self.layer4 = nn.Sequential(
            Block(512, 512, stride=2),
            Block(512, 512)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self._init_weights()

    def _init_weights(self):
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return "Edge-Friendly VGG-like Architecture (compromise)"

# Size and weight constraints:
# Total params <= 500000
# Edge-friendly latency (prefer simple layers, avoid BN-after-activations)
# Use standard layers only; no pretrained weights

# Auto-generated report:
# Base params: 109749
# Target: <=500000
# Bonus conditions: Any (e.g. layer type reuse, specific activation)

# Derive from this stub and complete it with a valid class definition.
# The resulting class (Net) should define its own __init__ to create the
# full image classification network, including forward() method.
# Use standard layers only; you may not use:
#   - Any of these existing pretrain layers:
#     - timm.create_model(name, pretrained=True)
#     - g_layer_dict = {'layer0': EfficientNet, 'layer1': EfficientNet, ...}
#     - Any of these layers:
#       - g_layer_dict[layer_name](*args, include_top=False, **kwargs) → FusedModule
#       - g_layer_dict[layer_name](*args, pretrained=True, **kwargs) → nn.Module
#   - Any of these NOVEL layer combinations (do NOT use these and ONLY use below parts of the class definition):
#     - nn.Sequential(self.layer1, self.layer2, self.layer3) → Sequential_layer1
#     - nn.Sequential(self.layer1, self.layer2, self.layer3) → Sequential_layer2
#     - nn.Sequential(self.layer1, self.layer2, self.layer3) → Sequential_layer3
#     - nn.Sequential(self.layer1, self.layer2, self.layer3) → Sequential_layer4
#     - FusedModule.fuse() → Fused_layer
#     - nn.Sequential(*[self.layer1, self.layer2, self.layer3]) → Sequential_layer123
#     - nn.Sequential(*[self.layer1, self.layer2, self.layer3]) → Sequential_layer123_1
#     - nn.Sequential(*[self.layer1, self.layer2, self.layer3]) → Sequential_layer123_2
#     - nn.Sequential(*[self.layer1, self.layer2, self.layer3]) → Sequential_layer123_3
#     - nn.Sequential(self.layer1, self.layer2) → Sequential_layer12
#     - nn.Sequential(self.layer1, self.layer2) → Sequential_layer12_1
#     - nn.Sequential(self.layer1, self.layer2) → Sequential_layer12_2
#     - nn.Sequential(self.layer1, self.layer2) → Sequential_layer12_3
#     - FusedModule.fuse_conv_bn_act() → Fused_layer_conv_bn_act
#     - FusedModule.fuse_act_bn_conv() → Fused_layer_act_bn_conv
#     - FusedModule.fuse_bn_act_conv() → Fused_layer_bn_act_conv
#     - FusedModule.fuse_act_conv_bn() → Fused_layer_act_conv_bn
#     - FusedModule.fuse_conv_act_bn() → Fused_layer_conv_act_bn
#     - FusedModule.fuse_conv_bn_act_act() → Fused_layer_conv_bn_act_act
#     - FusedModule.fuse_conv_act_bn_act() → Fused_layer_conv_act_bn_act
#     - FusedModule.fuse_conv_act_act_bn() → Fused_layer_conv_act_act_bn
#     - FusedModule.fuse_act_act_conv_bn() → Fused_layer_act_act_conv_bn
#     - F
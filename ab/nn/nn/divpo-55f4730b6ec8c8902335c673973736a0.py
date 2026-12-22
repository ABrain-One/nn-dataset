import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.downsample(identity)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2)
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
            Block(256, 256, stride=2),
            Block(256, 256)
        )
        self.layer4 = nn.Sequential(
            Block(256, 256, stride=2),
            Block(256, 256)
        )
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avg_pool(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Generate a unique name based on the block used
def unique_name(base_name, block):
    return base_name + ('_' + block.__name__.replace('Block', '').lower() if block != Block else '')

# Ensure all block names are unique
assert len(set(block.__name__ for block in [Block, *Net.__bases__])) == len(Net.__bases__) + 1

# Generate a unique Net name based on the block used for training
# Use the block name exactly as it appears in the class definition
# Do NOT use any other block names or the Net name itself
# The resulting name must be unique across all models (no duplicates)
name_base = 'model_1'

# The generated name should look like one of these:
# 'model_1_block' (if Block is used)
# 'model_1_resnet_block' (if ResNetBlock is used)
# 'model_1_resnext_block' (if ResNeXtBlock is used)
# 'model_1_mobilenet_block' (if MobileNetBlock is used)
# 'model_1_efficientnet_block' (if EfficientNetBlock is used)
# 'model_1_vit_block' (if ViTBlock is used)
# 'model_1_convnext_block' (if ConvNeXtBlock is used)
# 'model_1_swin_block' (if SwinBlock is used)
# 'model_1_csnet_block' (if CSNetBlock is used)
# 'model_1_coat_block' (if CoAtBlock is used)
# 'model_1_coat_block_a' (if CoAtBlockA is used)
# 'model_1_coat_block_b' (if CoAtBlockB is used)
# 'model_1_coat_block_c' (if CoAtBlockC is used)
# 'model_1_coat_block_d' (if CoAtBlockD is used)
# 'model_1_coat_block_e' (if CoAtBlockE is used)
# 'model_1_coat_block_f' (if CoAtBlockF is used)
# 'model_1_coat_block_g' (if CoAtBlockG is used)
# 'model_1_coat_block_h' (if CoAtBlockH is used)
# 'model_1_coat_block_i' (if CoAtBlockI is used)
# 'model_1_coat_block_j' (if CoAtBlockJ is used)
# 'model_1_coat_block_k' (if CoAtBlockK is used)
# 'model_1_coat_block_l' (if CoAtBlockL is used)
# 'model_1_coat_block_m' (if CoAtBlockM is used)
# 'model_1_coat_block_n' (if CoAtBlockN is used)
# 'model_1_coat_block_o' (if CoAtBlockO is used)
# 'model_1_coat_block_p' (if CoAtBlockP is used)
# 'model_1_coat_block_q' (if CoAtBlockQ is used)
# 'model_1_coat_block_r' (if CoAtBlockR is used)
# 'model_1_coat_block_s' (if CoAtBlockS is used)
# 'model_1_coat_block_t' (if CoAtBlockT is used)
# 'model_1_coat_block_u' (if CoAtBlockU is used)
# 'model_1_coat_block_v' (if CoAtBlockV is used)
# 'model_1_coat_block_w' (if CoAtBlockW is used)
# 'model_1_coat_block_x' (if CoAtBlockX is used)
# 'model_1_coat_block_y' (if CoAtBlockY is used)
# 'model_1_coat_block_z' (if CoAtBlockZ is used)
# 'model_1_coat_block_aa' (if CoAtBlockAA is used)
# 'model_1_coat_block_ab' (if CoAt
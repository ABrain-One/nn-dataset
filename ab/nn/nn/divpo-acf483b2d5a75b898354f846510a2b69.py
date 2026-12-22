import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def init_weights(self):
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
    
    def drop_path(self, x, drop_prob: float = 0., training: bool = False):
        if drop_prob == 0. or not training:
            return x
        keep_prob = 1 - drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor = torch.floor(random_tensor)  # binarize
        output = x.div(keep_prob) * random_tensor
        return output
    
    def forward(self, x):
        raise NotImplementedError

class ResBlock(Block):
    def __init__(self, in_channels, out_channels, stride=1, drop_path_prob=0.):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.drop_path = self.drop_path if drop_path_prob > 0. else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
        
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, x):
        residual = x
        out = self.bn1(self.conv1(x))
        out = self.bn2(self.conv2(out))
        out = self.drop_path(out)
        out += self.downsample(residual)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        drop_path_rate = 0.3
        layers_per_block = 2
        block_width = 64
        depth = 5
        total_blocks = (depth // layers_per_block) * 2
        num_blocks = [total_blocks // 2, total_blocks // 4, total_blocks // 8]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, block_width, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(block_width),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = self._make_layer(block_width, block_width, num_blocks[0], 1, drop_path_rate)
        self.layer2 = self._make_layer(block_width, block_width * 2, num_blocks[1], 2, drop_path_rate)
        self.layer3 = self._make_layer(block_width * 2, block_width * 4, num_blocks[2], 2, drop_path_rate)
        self.layer4 = nn.Sequential(
            nn.Conv2d(block_width * 4, block_width * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(block_width * 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(block_width * 4, block_width * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(block_width * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Linear(block_width * 4, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride, drop_path_prob):
        layers = []
        layers.append(ResBlock(in_channels, out_channels, stride, drop_path_prob))
        for i in range(1, blocks):
            layers.append(ResBlock(out_channels, out_channels, 1, drop_path_prob))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.stem(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = out.view(out.size(0), -1)
        out = self.classifier(out)
        return out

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
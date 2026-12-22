import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(Block, 32, 32, 3, 1)
        self.layer2 = self.make_layer(Block, 32, 64, 3, 2)
        self.layer3 = self.make_layer(Block, 64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, block, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    target_params = 500000
    current_params = count_params(model)

    if current_params < target_params:
        # Design a smaller version of the model
        prm['width_mult'] = 0.5
        prm['depth_mult'] = 0.5
        prm['out_channels'] = [int(c * prm['width_mult']) for c in (32, 64, 128)]

        # Adjust layer counts based on remaining parameters
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        out_channels = prm['out_channels']
        blocks_per_stage = [2, 2, 2]
        blocks_per_stage[0] = max(1, int(blocks_per_stage[0] * prm['depth_mult']))
        blocks_per_stage[1] = max(1, int(blocks_per_stage[1] * prm['depth_mult']))
        blocks_per_stage[2] = max(1, int(blocks_per_stage[2] * prm['depth_mult']))

        total_blocks = sum(blocks_per_stage)
        actual_blocks = total_blocks
        while count_params(model) > target_params:
            actual_blocks -= 1
            if actual_blocks < total_blocks:
                # Remove blocks from the smallest stage
                blocks_per_stage[2] = actual_blocks
                total_blocks = sum(blocks_per_stage)
                model = Net(in_shape, out_shape, prm, device)
            else:
                # Remove channels from the smallest block
                smallest_stage = min(enumerate(blocks_per_stage), key=lambda x: x[1])[0]
                out_channels[smallest_stage] = max(out_channels[smallest_stage] - 1, 16)
                blocks_per_stage[smallest_stage] = sum(blocks_per_stage) - 1
                total_blocks = sum(blocks_per_stage)
                model = Net(in_shape, out_shape, prm, device)

    model.to(device)
    return model
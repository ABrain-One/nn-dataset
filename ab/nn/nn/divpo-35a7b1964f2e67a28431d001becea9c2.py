import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=6):
        super().__init__()
        hidden_channels = int(in_channels * expansion)
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, groups=hidden_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels)
        self.conv3 = nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEModule(out_channels, 16)
        self.skip = (in_channels == out_channels) and (stride == 1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out = self.se(out)

        if self.skip:
            out += x
        out = self.relu(out)
        return out

class SEModule(nn.Module):
    def __init__(self, channels, reduction):
        super(SEModule, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // reduction, kernel_size=1, padding=0, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(channels // reduction, channels, kernel_size=1, padding=0, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        module_input = x
        x = self.avg_pool(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return module_input * self.sigmoid(x)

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
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32, expansion=6),
            Block(32, 64, stride=2),
            Block(64, 64, expansion=6),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=2)
        )
        self.layer1 = self._make_layer(128, 128, 3, 1, 2)
        self.layer2 = self._make_layer(128, 256, 3, 1, 2, expansion=6)
        self.layer3 = self._make_layer(256, 512, 3, 1, 2, expansion=6)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)

        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride, num_modules, expansion=1):
        module = []
        module.append(Block(in_channels, out_channels, stride, expansion))
        for _ in range(1, num_modules):
            module.append(Block(out_channels, out_channels, 1, expansion))
        return nn.Sequential(*module)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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

    def get_parameters(self):
        return self.parameters()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_macs(self, input_size):
        # Assuming input_size is (B, C, H, W) and it's already on the same device as the model
        dummy_input = torch.randn(*input_size).to(self.device)
        flops, _ = torchvision.utils.flops_counter._count_conv_flop_avx2(self.stem, dummy_input)
        for layer in [self.layer1, self.layer2, self.layer3]:
            for block in layer:
                block_flops, _ = torchvision.utils.flops_counter._count_conv_flop_avx2(block, dummy_input)
                flops += block_flops
        return flops // 2  # Divide by 2 to account for both forward and backward passes

    def get_memory(self, input_size):
        input_data = torch.rand(*input_size).to(self.device)
        mem_usage = torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        for layer in [self.stem, self.layer1, self.layer2, self.layer3]:
            for module in layer:
                before = torch.cuda.memory_reserved(self.device)
                module(input_data)
                mem_usage += torch.cuda.memory_reserved(self.device) - before
        return mem_usage

    def profile(self, input_size):
        flops = self.get_macs(input_size)
        mem_usage = self.get_memory(input_size)
        params = self.count_parameters()
        return params, flops, mem_usage

    def get_layer_channels(self):
        return [32, 128, 256, 512]

    def get_out_channels(self):
        return [32, 64, 128, 256, 512]

    def get_block_config(self, index):
        layer_channels = self.get_layer_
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
        self.layer1 = self.make_layer(Block, 32, 32, 3, stride=1)
        self.layer2 = self.make_layer(Block, 32, 64, 3, stride=2)
        self.layer3 = self.make_layer(Block, 64, 128, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, block, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(block(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Generate a unique set of module names to avoid common names
used_names = set()

# Generate a set of block names that have not been used in the model
def get_unique_block_names(num_blocks):
    base_name = 'Block'
    for i in range(num_blocks):
        current_name = f'{base_name}{i + 1}'
        while current_name in used_names:
            i += 1
            current_name = f'{base_name}{i + 1}'
        used_names.add(current_name)
    return used_names

# Estimate the number of blocks based on the given parameters
def estimate_num_blocks(params):
    # This is a simple heuristic to estimate the number of blocks
    # based on the total number of parameters and the target number of parameters per block.
    total_params = 500000
    target_params_per_block = total_params / 4  # Empirical value, can be adjusted
    num_blocks = total_params / (32 * 32 * 3 * 32 * 3 * 1 * 2 + 32 * 3 * 3 * 32 * 1 * 2 + 32 * 3 * 32 * 32 * 1 * 2 + 32 * 3 * 32 * 32 * 1 * 2)
    return int(num_blocks)

# Generate the final layer configuration based on the estimated number of blocks
def generate_final_layer_config(num_blocks):
    block_names = get_unique_block_names(num_blocks)
    in_channels = 32
    layers = []
    for i, block_name in enumerate(block_names):
        out_channels = 32 * (2 ** (i % 2))
        layers.append((block_name, Block(in_channels, out_channels)))
        in_channels = out_channels
    return layers

# Generate the final layer configuration based on the estimated number of blocks
def generate_final_layer_config(num_blocks):
    block_names = get_unique_block_names(num_blocks)
    in_channels = 32
    layers = []
    for i, block_name in enumerate(block_names):
        out_channels = 32 * (2 ** (i % 2))
        layers.append((block_name, Block(in_channels, out_channels)))
        in_channels = out_channels
    return layers

def get_model_complexity_info(model, input_size):
    x = torch.randn(*input_size)
    flops, params = profile(model, inputs=(x,), verbose=False)
    flops_list = [flops]
    params_list = [params]
    return flops_list, params_list

def calculate_num_params(layers, in_channels, in_height, in_width):
    dummy_input = torch.randn(1, in_channels, in_height, in_width)
    total_params = sum(p.numel() for p in layers[0][1].parameters() if p.requires_grad)
    total_flops = 0

    for name, layer in layers:
        if layer.__class__.__name__ == 'AdaptiveAvgPool2d':
            total_flops += sum(p.numel() for p in layer.parameters() if p.requires_grad)
        else:
            total_flops += flops_count(layer, dummy_input)

    return total_params, total_flops

def calculate_num_params(layers, in_channels, in_height, in_width):
    dummy_input = torch.randn(1, in_channels, in_height, in_width)
    total_params = sum(p.numel() for p in layers[0][1].parameters() if p.requires_grad)
    total_flops = 0

    for name, layer in layers:
        if layer.__class__.__name__ == 'AdaptiveAvgPool2d':
            total_flops += sum(p.numel() for p in layer.parameters() if p.requires_grad)
        else:
            total_flops += flops_count(layer, dummy_input)

    return total_params, total_flops
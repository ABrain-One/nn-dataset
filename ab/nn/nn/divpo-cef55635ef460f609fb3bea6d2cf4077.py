import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=0.2)
        self.fc1 = nn.Linear(32 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self.to(device)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_train_setup(net, prm):
    device = torch.device('cpu')
    inputs = torch.randn(1, *net.in_shape[1:])
    net.train_setup(prm)
    outputs = net(inputs)
    assert outputs.shape[0] == 1
    assert outputs.shape[1] == net.out_shape[0]

def train_setup(net, prm):
    device = torch.device('cpu')
    inputs = torch.randn(1, *net.in_shape[1:])
    net.train_setup(prm)
    outputs = net(inputs)
    assert outputs.shape[0] == 1
    assert outputs.shape[1] == net.out_shape[0]

def get_equivalent_block(block):
    if isinstance(block, (nn.ReLU, nn.ReLU6)):
        return nn.ReLU(inplace=True)
    elif isinstance(block, nn.MaxPool2d):
        return nn.MaxPool2d(kernel_size=2, stride=2)
    elif isinstance(block, nn.AvgPool2d):
        return nn.AdaptiveAvgPool2d((6, 6))
    elif isinstance(block, nn.Dropout):
        return nn.Dropout(p=0.2)
    elif isinstance(block, nn.Linear):
        return nn.Linear(block.in_features, block.out_features)
    else:
        return block

def prune_block(block, block_type, ratio=0.5):
    if isinstance(block, block_type):
        num_elements = block.weight.numel()
        num_to_remove = int(num_elements * ratio)
        if block_type in [nn.Linear, nn.Conv2d]:
            indices_to_remove = torch.randperm(num_elements)[:num_to_remove]
            mask = torch.ones_like(block.weight)
            mask[indices_to_remove] = 0
            block.weight.data *= mask
        elif block_type == nn.BatchNorm2d:
            block.weight.data *= 0
            block.bias.data *= 0
        elif block_type == nn.ReLU:
            block.inplace = False
            block.forward = lambda x: x * (x > 0)
        elif block_type == nn.AdaptiveAvgPool2d:
            block.output_size = (int(block.output_size[0] * ratio), int(block.output_size[1] * ratio))
        elif block_type == nn.Dropout:
            block.p = block.p * ratio
    return block

def prune_equivalent_block(block, ratio=0.5):
    block_type = type(block)
    if isinstance(block, (nn.ReLU, nn.ReLU6)):
        block_type = nn.ReLU
    elif isinstance(block, nn.MaxPool2d):
        block_type = nn.MaxPool2d
    elif isinstance(block, nn.AvgPool2d):
        block_type = nn.AdaptiveAvgPool2d
    elif isinstance(block, nn.Dropout):
        block_type = nn.Dropout
    elif isinstance(block, nn.Linear):
        block_type = nn.Linear
    return prune_block(block, block_type, ratio)

def prune_module(module, ratio=0.5):
    new_blocks = []
    for block in module:
        new_block = prune_equivalent_block(block, ratio)
        if new_block is not None:
            new_blocks.append(new_block)
    return new_blocks

def get_equivalent_modules(modules):
    new_modules = []
    for block in modules:
        new_block = get_equivalent_block(block)
        if new_block is not None:
            new_modules.append(new_block)
    return new_modules

def prune_module_ratio(module, ratio):
    return prune_module(module, ratio)

def prune_module_params(module, max_params):
    total_params = sum(p.numel() for p in module.parameters())
    ratio = max_params / total_params
    return prune_module_ratio(module, ratio)

def get_equivalent_modules_ratio(modules, ratio):
    new_modules = []
    for block in modules:
        new_block = get_equivalent_block(block)
        if new_block is not None:
            new_modules.append(new_block)
    return new_modules

def prune_module_params(module, max_params):
    total_params = sum(p.numel() for p in module.parameters())
    ratio = max_params / total_params
    return prune_module_ratio(module, ratio)

def prune_module_params_ratio(module, max_params, ratio):
    total_params = sum(p.numel() for p in module.parameters())
    ratio = min(ratio, max_params / total_params)
    return prune_module_ratio(module, ratio)

def prune_module_params_max_ratio(module, max_params, ratio):
    total_params = sum(p.numel() for p in module.parameters())
    ratio = min(ratio, max_params / total_params)
    return prune_module_ratio(module, ratio)

def prune_block_params(block, max_params):
    total_params = block.weight.numel()
    ratio = max_params / total_params
    return prune_block(block, type(block), ratio)

def prune_block_params_ratio(block, max_params, ratio):
    total_params = block.weight.num
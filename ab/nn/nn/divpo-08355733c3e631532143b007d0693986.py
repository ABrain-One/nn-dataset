import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 2, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, out_shape[0])
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def check_train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    inputs = torch.randn(1, 3, 32, 32, requires_grad=True)
    labels = torch.randint(0, 10, (1,), dtype=torch.long)
    net.train_setup(prm)
    outputs = net(inputs)
    loss = net.criteria(outputs, labels)
    loss.backward()
    return not next(net.parameters()).grad is None

def get_model_complexity_info(net, in_shape, out_shape, prune_ratio=0.0, device='cpu'):
    net = Net(in_shape, out_shape, {'lr': 0.01, 'momentum': 0.9}, device)
    x = torch.randn(1, *in_shape)
    total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    flops = torch.profiler.flops(net, inputs=(x,), verbose=False)
    macs = flops / 2
    params_after_pruning = total_params * prune_ratio
    target_params = max(round(params_after_pruning), 1)
    pruning_ratio = max(1 - (total_params / target_params), 0)
    return total_params, macs, pruning_ratio

def prune_model_by_ratio(net, ratio, device):
    net = Net(net.in_shape, net.out_shape, net.prm, device)
    net.load_state_dict(net.state_dict())
    total_params = sum(p.numel() for p in net.parameters())
    num_to_prune = round(total_params * ratio)
    all_params = list(net.parameters())
    num_pruned = 0
    for param in all_params:
        if num_pruned >= num_to_prune:
            break
        if param.requires_grad:
            num_pruned += param.numel()
            param.data.fill_(0)
    net.to(device)
    return net

def prune_by_target_complexity(net, in_shape, out_shape, target_params, device):
    net = Net(in_shape, out_shape, net.prm, device)
    net.load_state_dict(net.state_dict())
    total_params = sum(p.numel() for p in net.parameters())
    pruning_ratio = (total_params - target_params) / total_params
    return prune_model_by_ratio(net, pruning_ratio, device)

def prune_by_target_flops(net, in_shape, out_shape, target_flops, device):
    net = Net(in_shape, out_shape, net.prm, device)
    net.load_state_dict(net.state_dict())
    total_params, total_flops, pruning_ratio = get_model_complexity_info(net, in_shape, out_shape)
    target_flops = min(max(target_flops, 1), total_flops)
    pruning_ratio = 1 - (total_flops / target_flops)
    return prune_model_by_ratio(net, pruning_ratio, device)

def prune_model(net, in_shape, out_shape, target_complexity, device):
    if 'params' in target_complexity:
        target_params = target_complexity['params']
        return prune_by_target_complexity(net, in_shape, out_shape, target_params, device)
    elif 'flops' in target_complexity:
        target_flops = target_complexity['flops']
        return prune_by_target_flops(net, in_shape, out_shape, target_flops, device)
    else:
        raise ValueError("Invalid target complexity specification.")

def prune_ratio_by_target_flops(net, in_shape, out_shape, target_flops, device):
    net = Net(in_shape, out_shape, net.prm, device)
    net.load_state_dict(net.state_dict())
    total_params, total_flops, pruning_ratio = get_model_complexity_info(net, in_shape, out_shape)
    target_flops = min(max(target_flops, 1), total_flops)
    pruning_ratio = 1 - (total_flops / target_flops)
    return pruning_ratio

def prune_ratio_by_target_params(net, in_shape, out_shape, target_params, device):
    net = Net(in_shape, out_shape, net.prm, device)
    net.load_state_dict(net.state_dict())
    total_params = sum(p.numel() for p in net.parameters())
    pruning_ratio = (total_params - target_params) / total_params
    return pruning_ratio

def get_best_pruning_ratio(net, in_shape, out_shape, target_complexity, device):
    if 'flops' in target_complexity:
        return prune_ratio_by_target_flops
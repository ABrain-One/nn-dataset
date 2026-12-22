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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 64, 3, 1)
        self.layer2 = self._make_layer(64, 128, 3, 2)
        self.layer3 = self._make_layer(128, 256, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride=stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0001
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.downsample(identity)
        out = self.relu(out)

        return out

def check_requirements(reqs):
    missing = []
    for r in reqs:
        if r not in supported_hyperparameters():
            missing.append(r)
    return missing

def make_divisible(v, divisor=8, min_value=None, round_limit=0.9):
    min_value = min_value or divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < round_limit * v:
        new_v += divisor
    return new_v

def validate_hyperparameters(prm):
    missing = check_requirements(prm)
    if missing:
        raise ValueError(f"Missing required hyperparameter(s): {missing}")

def get_block_count(block_type, prm):
    validate_hyperparameters(prm)
    return make_divisible(prm.get('blocks', 1), min_value=1, divisor=4)

def get_block_channels(block_type, prm):
    validate_hyperparameters(prm)
    in_channels = make_divisible(prm.get('in_channels', 32), min_value=32, divisor=8)
    out_channels = make_divisible(prm.get('out_channels', in_channels), min_value=32, divisor=8)
    return in_channels, out_channels

def get_model_size(model, in_shape, out_shape):
    x = torch.rand(in_shape)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    flops = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=1, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/tmp')
    )(model)(x)
    return params, flops

def get_best_hyperparameters(trial, prm, block_type, in_shape, out_shape):
    params, flops = get_model_size(Net(in_shape, out_shape, prm, trial.device), in_shape, out_shape)

    if params > trial.hyperparameters.get('params_limit', 500000):
        trial.report(1, 0)
        return False

    if flops > trial.hyperparameters.get('flops_limit', 1e10):
        trial.report(1, 0)
        return False

    trial.report(0, 0)
    return True

def create_target_hyperparameters(trial, prm, block_type, in_shape, out_shape):
    base_prm = {
        'lr': trial.suggest_categorical('lr', [0.01, 0.001]),
        'momentum': trial.suggest_categorical('momentum', [0.9, 0.8, 0.7]),
        'weight_decay': trial.suggest_categorical('weight_decay', [0.0001, 0.00001]),
        'dropout': trial.suggest_categorical('dropout', [0.3, 0.2, 0.1]),
    }

    if not get_best_hyperparameters(trial, base_prm, block_type, in_shape, out_shape):
        return None

    trial.set_hyperparameters(base_prm)

    blocks_count = get_block_count(block_type, base_prm)
    in_channels
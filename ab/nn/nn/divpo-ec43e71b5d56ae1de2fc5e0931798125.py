import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Follow the guidance for channel count
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.features = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, val_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.learn([(inputs, labels)])
    correct, total = validate_model(model, val_data, device)
    return correct / total

def validate_model(model, data, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct, total

def make_even(shape, out_shape):
    return (shape[0] % 2 == 0,) + shape

def neighbors(idx):
    return [i for i in range(max(0, idx - 1), min(idx + 2, 3)) if i != idx]

def adjacent_channels(idx, in_channels, out_channels, prm, device):
    out_channels = out_channels // 3 * 3
    used_channels = []
    for _ in range(3):
        candidates = list(range(in_channels))
        for _ in range(3):
            channel_idx = neighbors(idx)
            for c in channel_idx:
                if c not in used_channels:
                    candidates.remove(c)
        if candidates:
            channel = min(candidates, key=lambda c: abs(c - idx))
        else:
            channel = min(range(in_channels), key=lambda c: abs(c - idx))
        used_channels.append(channel)
    return used_channels

def channel_shuffle(channels_in, channels_out, prm, device):
    used_channels = adjacent_channels(channels_in, channels_out, prm, device)
    used_channels_count = len(used_channels)
    shuffle_order = [0, 1, 2]
    shuffle_order.remove(used_channels.index(channels_in))
    shuffle_order.insert(0, channels_in)
    shuffle_order = [used_channels[i] for i in shuffle_order]
    return shuffle_order

def create_target(prm, device, in_shape, out_shape):
    channels_out = out_shape[0]
    channels_in = in_shape[0]
    shuffle_order = channel_shuffle(channels_in, channels_out, prm, device)
    shuffle_order.append(shuffle_order.pop(shuffle_order.index(channels_in)))
    return shuffle_order

def old_channels_out(shuffle_order, out_channels):
    return sum(shuffle_order.index(c) == 2 for c in shuffle_order) * 3

def old_channels_in(shuffle_order):
    return shuffle_order[shuffle_order.index(channels_in)] if shuffle_order.index(channels_in) < 3 else channels_in

def final_channels(shuffle_order, channels_out):
    final_channels_out = old_channels_out(shuffle_order, channels_out)
    final_channels_in = old_channels_in(shuffle_order)
    return final_channels_out, final_channels_in

def check_prm_contains_keys(prm, keys_to_check):
    return all(key in prm for key in keys_to_check)

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0)

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout', 'weight_decay'}

def get_hyperparameters(prm):
    return {
        'lr': get_learning_rate(prm),
        'momentum': get_momentum(prm),
        'dropout': get_dropout(prm),
        'weight_decay': get_weight_decay(prm)
    }

def get_final_channels(in_channels, out_channels, prm):
    if check_prm_contains_keys(prm, ['shuffle_order']):
        shuffle_order = prm['shuffle_order']
    else:
        shuffle_order = create_target(prm, torch.device('cpu'), in_channels, out_channels)
        prm['shuffle_order'] = shuffle_order
    final_channels_out, final_channels
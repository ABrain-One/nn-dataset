import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Generate params
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_input_size(in_shape):
    if len(in_shape) == 4:  # channels-first
        return in_shape[1], 6, 6  # C, H, W
    else:  # assume channels-last and square input
        size = int(in_shape[0]**0.5)
        return size, size  # H, W

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    target_params = 500000
    base_channels = [32, 32, 64, 128]
    in_channels = in_channels if in_channels == 3 else 1

    layers = []
    total_params = 0
    input_size = get_input_size(in_shape)

    layers.append(nn.Conv2d(in_channels, base_channels[0], kernel_size=3, stride=1, padding=1))
    layers.append(nn.BatchNorm2d(base_channels[0]))
    layers.append(nn.ReLU(inplace=True))
    total_params += count_params(nn.Sequential(*layers))

    for i, out_channels in enumerate(base_channels):
        if i > 0:
            input_size = (input_size[0] // 2, input_size[1] // 2)
        layers.append(Block(out_channels, out_channels))
        total_params += count_params(nn.Sequential(*layers))

    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    total_params += count_params(nn.Sequential(*layers))

    for out_channels in base_channels[1:] + [128]:
        layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        total_params += count_params(nn.Sequential(*layers))

        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        total_params += count_params(nn.Sequential(*layers))

    layers.append(nn.AdaptiveAvgPool2d(input_size))
    layers.append(nn.Flatten())
    total_params += count_params(nn.Sequential(*layers))

    layers.append(nn.Dropout(p=prm.get('dropout', 0.2)))
    total_params += count_params(nn.Sequential(*layers))

    feature_dim = 128 * input_size[0] * input_size[1]
    layers.append(nn.Linear(feature_dim, 512))
    layers.append(nn.ReLU(inplace=True))
    total_params += count_params(nn.Sequential(*layers))

    layers.append(nn.Linear(512, out_shape[0]))
    total_params += count_params(nn.Sequential(*layers))

    model = Net(in_shape, out_shape, prm, device)
    model.features = nn.Sequential(*layers)
    model.to(device)

    # Prune and train to fit within the parameter limit
    total_params_old = total_params
    for param in model.parameters():
        param.requires_grad = True
    torch.nn.utils.prune.l1_unstructured(model.features, name="weight", amount=0.5)
    total_params = count_params(model)
    pruning_ratio = (total_params_old - total_params) / total_params_old
    while total_params > target_params:
        for param in model.parameters():
            param.requires_grad = False
        torch.nn.utils.prune.remove(model.features, "weight")
        pruning_ratio *= 0.9
        pruning_threshold = max(0.05, pruning_ratio)
        torch.nn.utils.prune.l1_unstructured(model.features, name="weight", amount=pruning_threshold)
        total_params = count_params(model)
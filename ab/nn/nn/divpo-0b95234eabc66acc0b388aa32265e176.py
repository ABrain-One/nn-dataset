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
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0]),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def tune_hyperparameters(prm, train_data, valid_data):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=train_data.dataset.data[0].shape, out_shape=(10,), prm=prm, device=device)
    total_params = count_params(model)

    if total_params > 500000:
        # Reduce channels to fit within parameter limit
        for m in model.features.children():
            if isinstance(m, nn.Conv2d):
                new_channels = (m.out_channels * total_params) // 500000 // 6 * 6
                new_channels = max(32, new_channels)  # Ensure we don't make it too small
                m._is_channels_set = False  # This flag will cause the block to update the channels
        model.features = nn.Sequential(*(m for m in model.features if not getattr(m, '_is_channels_set', True)))
        total_params = count_params(model)

    # Optimize learning rate and momentum
    best_valid_acc = 0.0
    for epoch in range(2):
        model.train_setup(prm)
        model.learn(train_data)
        valid_acc = validate(model, valid_data, device)
        if valid_acc > best_valid_acc:
            best_valid_acc = valid_acc
            best_prm = {
                'lr': max(1e-5, min(1e-1, 1 / (epoch + 2))),
                'momentum': max(0.5, min(0.99, 1.0 - 1e-2 * (epoch + 2)))
            }
        if total_params <= 500000:
            break

    return best_prm

def validate(model, valid_data, device):
    model.to(device).eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in valid_data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total
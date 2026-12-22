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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (6, 6))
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(in_shape, prm, device):
    model = Net(in_shape, (1,), prm, device)
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    _ = model.features[:3]  # lock to first conv
    initial_params = count_params(model)
    block_channels = [32, 32, 64, 128]
    channels_tried = []
    for channels in block_channels:
        model.features[3] = Block(in_channels, channels)
        model.features[4] = Block(channels, channels)
        model.features[5] = Block(channels, channels)
        model.to(device)
        for param in model.parameters():
            param.requires_grad = True
        for _ in range(2):
            try:
                model.train()
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
                for inputs, labels in [(torch.randn(4, *in_shape), torch.zeros(4, dtype=torch.long, device=device))]:
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = nn.CrossEntropyLoss()(outputs, labels)
                    loss.backward()
                    optimizer.step()
                current_params = count_params(model)
                if current_params <= 500000:
                    channels_tried.append(channels)
                    break
            except Exception as e:
                print(f"Training with {channels} channels failed: {e}")
        model = Net(in_shape, (1,), prm, device)
        if channels_tried:
            return max(channels_tried)
    return in_channels  # fallback if no valid channel count found

def generate_unique_id():
    return ''.join(random.choices(string.ascii_lowercase, k=10))

def train_and_save(in_shape, out_shape, prm):
    device = torch.device('cpu')
    best_channels = get_best_channels(in_shape, prm, device)
    model_id = generate_unique_id()
    print(f"Best channels for {model_id}: {best_channels}")
    model = Net(in_shape, out_shape, prm, device)
    model.learn(train_data)
    torch.save(model.state_dict(), f'/models/{model_id}.pth')
    print(f'Saved model {model_id} at {best_channels} channels')
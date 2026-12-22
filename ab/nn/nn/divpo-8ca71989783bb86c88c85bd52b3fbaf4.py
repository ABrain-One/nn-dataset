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
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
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
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Auto-generated design constraint: params <= 500000.
# Analyze in_shape and derive the first conv's input channels.
# Use [batch, channels, height, width] format for input shape analysis.
# The resulting model MUST use channels-first (C, H, W) ordering and NOT include:
# - nn.AdaptiveAvgPool2d or nn.AdaptiveMaxPool2d
# - nn.MaxPool2d with stride > 1 (to avoid spatial downsampling)
# - nn.Upsample, nn.Interpolate, or any layer that would upsample
# - nn.BatchNorm1d, nn.LayerNorm, or any norm that isn't 2D (per-channel)
# - any GroupNorm or any norm that isn't part of the standard PyTorch library
# - any RNN, LSTM, or Transformer layers (to ensure edge-friendly latency)
# - any non-standard loss functions or regularizers (use nn.CrossEntropyLoss only)
# - any auxiliary heads or branches that don't contribute to the final output shape.
# Output shape MUST be (N, C, H, W) and match the expected output format of the training data.

def get_best_hyperparameters(trial):
    # Optimize learning rate and momentum
    lr = trial.suggest_loguniform('lr', 1e-4, 1e-1)
    momentum = trial.suggest_uniform('momentum', 0.6, 0.99)
    return {'lr': lr, 'momentum': momentum}

def train_setup(self, prm):
    self.criteria = nn.CrossEntropyLoss().to(self.device)
    self.optimizer = torch.optim.SGD(
        self.parameters(),
        lr=prm['lr'],
        momentum=prm['momentum']
    )
    self.to(self.device)

def learn(self, train_data):
    self.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        self.optimizer.zero_grad()
        outputs = self(inputs)
        loss = self.criteria(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        self.optimizer.step()

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm = {'lr': 0.01, 'momentum': 0.9}  # Fixed hyperparameters
    return model

def check_train_setup(model):
    prm = {'lr': 0.01, 'momentum': 0.9}  # Fixed hyperparameters
    inputs = torch.randn(1, 3, 32, 32)  # Example input
    labels = torch.empty(1, dtype=torch.long).random_(10)
    train_data = [(inputs, labels)]
    model.train_setup(prm)
    next(model.parameters()).requires_grad = True
    model.learn(train_data)
    assert next(model.parameters()).grad is not None
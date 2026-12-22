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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derived from input shape
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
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
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_shape(prm):
    return None

def train_setup(prm):
    device = torch.device('cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    return model, prm

def get_learning_rate(model):
    return model.optimizer.param_groups[0]['lr']

def count_params(model):
    return model.count_params()

def score_model(model, val_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def get_best_hyperparameters(train_loader, val_loader, prm):
    best_acc = 0.0
    best_hyperparams = None
    for lr in [0.01, 0.001]:
        for momentum in [0.9, 0.8]:
            curr_prm = prm.copy()
            curr_prm['lr'] = lr
            curr_prm['momentum'] = momentum
            model, prm_updated = train_setup(curr_prm)
            try:
                model.learn(train_loader)
                acc = score_model(model, val_loader)
                if acc > best_acc:
                    best_acc = acc
                    best_hyperparams = curr_prm
                    if best_acc >= 0.85:
                        return best_hyperparams
            except Exception as e:
                print(f"Training failed with error: {e}")
    return best_hyperparams

def get_model_shape(model):
    return (32, 3, 32, 32)

def evaluate_model(train_loader, val_loader, prm):
    try:
        model, prm = train_setup(prm)
        best_hyperparams = get_best_hyperparameters(train_loader, val_loader, prm)
        lr = get_learning_rate(model)
        model.learn(train_loader)
        final_acc = score_model(model, val_loader)
        params = count_params(model)
        assert params <= 500000, "Model exceeds parameter limit."
        assert final_acc >= 0.80, "Model accuracy is below threshold."
        return True, {"accuracy": final_acc, "params": params, "hyperparameters": best_hyperparams, "learning_rate": lr}
    except Exception as e:
        return False, str(e)
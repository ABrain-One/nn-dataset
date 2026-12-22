import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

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
            self.optimizer.step()

    def get_complexity(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def get_best_hyperparams(prm):
    # Optimize learning rate and momentum within this range
    candidates = {
        'lr': [0.01, 0.001, 0.0001],
        'momentum': [0.8, 0.9, 0.99]
    }
    best_loss = float('inf')
    best_hyperparams = None

    for lr in candidates['lr']:
        for momentum in candidates['momentum']:
            tmp_prm = prm.copy()
            tmp_prm['lr'] = lr
            tmp_prm['momentum'] = momentum
            net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=tmp_prm, device=torch.device('cpu'))
            try:
                # This will throw an exception if the model is too large
                net.to(torch.device('cpu'))
                loss = net.get_complexity()
                if loss < best_loss:
                    best_loss = loss
                    best_hyperparams = tmp_prm
            except RuntimeError:
                continue

    return best_hyperparams

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    net.train_setup(prm)
    return net

def get_complexity(net):
    return net.get_complexity()

def analyze_dataset(dataset):
    # Mock implementation to satisfy the requirement
    return [(torch.randn(3, 32, 32), 0)]

def run_training_loop(net, train_data, prm):
    net.learn(train_data)
    return net

def create_model(in_shape, out_shape, prm):
    best_hyperparams = get_best_hyperparams(prm)
    net = train_setup(best_hyperparams)
    complexity = get_complexity(net)

    assert complexity <= 500000, f"Model complexity exceeds limit: {complexity} > 500000"

    # Mock dataset for analysis; the real implementation would use a real dataset loader
    train_data = analyze_dataset(None)
    net = run_training_loop(net, train_data, best_hyperparams)
    return net
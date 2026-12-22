import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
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
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]['lr']

    def set_learning_rate(self, lr):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def to_device(self, device):
        self.to(device)

    def get_device(self):
        return next(self.parameters()).device

def check_trace(m, x):
    try:
        return torch.jit.trace(m, x)
    except RuntimeError:
        return None

def train_check_inference(model, in_shape, prm):
    model.train()
    inputs = torch.rand(in_shape)
    labels = torch.zeros(in_shape[0], dtype=torch.long)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    criterion = nn.CrossEntropyLoss()

    for _ in range(10):
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        traceable = check_trace(model, inputs)
        if traceable:
            print("Model is traceable.")
        else:
            print("Model is not traceable.")
        output = model(inputs)
        assert output.dim() == 2 and output.size(0) == in_shape[0]

def get_best_channels(self, in_shape, prm, device):
    best_params = None
    best_acc = 0.0

    for in_channels in [32, 64, 128]:
        for _ in range(3):
            model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
            model.to(device)
            train_check_inference(model, in_shape, prm)
            params = model.count_params()
            if params <= 500000:
                accuracy = self.evaluate(model, device)
                if accuracy > best_acc:
                    best_acc = accuracy
                    best_params = in_channels

    return best_params

def evaluate(self, model, device):
    model.eval()
    test_loader = self.get_test_loader(device)
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def get_test_loader(self, device):
    # Define your test data loader here
    pass

def run(prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_shape = (3, 32, 32)  # channels-first (C, H, W)
    out_shape = (10,)
    best_in_channels = None

    try:
        best_in_channels = int(prm.get('best_in_channels', ''))
    except ValueError:
        pass

    if not best_in_channels:
        best_in_channels = get_best_channels(
            get_best_channels,
            in_shape,
            prm,
            device
        )
        prm['best_in_channels'] = str(best_in_channels)

    model = Net(in_shape, out_shape, prm, device)
    train_check_inference(model, in_shape, prm)
    return model.get_params()

def get_params():
    return {
        'lr': 0.01,
        'momentum': 0.9,
        'best_in_channels': ''
    }

def get_model(in_shape, out_shape, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return run(prm)

def supported_hyperparameters():
    return {'lr', 'momentum'}
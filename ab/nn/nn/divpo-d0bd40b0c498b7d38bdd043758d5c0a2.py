import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            Block(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1, stride=1),
            Block(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(in_channels=32, out_channels=64, kernel_size=3, padding=1, stride=1),
            Block(in_channels=64, out_channels=64, kernel_size=3, padding=1, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(6 * 6 * 64, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5))
        )
        self.classifier = nn.Linear(512, out_shape[0])
        self.to(device)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 5e-4)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __repr__(self):
        return "EdgeFriendlyNet"

def check_accuracy(loader, model, device="cuda"):
    num_correct = 0
    num_samples = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum()
            num_samples += predictions.size(0)

    model.train()
    return num_correct.float() / num_samples

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class EdgeFriendlyNet(nn.Module):
    def __init__(self, in_shape, out_shape, prm):
        super().__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Net(in_shape, out_shape, prm, self.device)
        self.prm = prm

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
        self.model.train_setup(prm)

    def learn(self, train_data):
        self.model.learn(train_data)

    def get_params(self):
        return count_parameters(self.model)

    def get_dropout(self):
        return self.model.features[-1].dropout.p

    def get_model(self):
        return self.model

    def get_learning_rate(self):
        return self.prm.get('lr', 0.01)

    def get_momentum(self):
        return self.prm.get('momentum', 0.9)

    def get_weight_decay(self):
        return self.prm.get('weight_decay', 5e-4)

    def get_dropout(self):
        return self.prm.get('dropout', 0.5)

    def __repr__(self):
        return "EdgeFriendlyNet"

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout', 'weight_decay'}

def build_model(in_shape, out_shape, prm):
    model = EdgeFriendlyNet(in_shape, out_shape, prm)
    return model
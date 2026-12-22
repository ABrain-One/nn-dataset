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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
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
        x = nn.functional.relu(x, inplace=True)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_output_shape(self):
        batch_size = 1
        dummy_input = torch.randn(batch_size, *self.conv1.in_shape)
        with torch.no_grad():
            output = self(dummy_input)
        return output.shape

    def to_device(self, device):
        self.to(device)

    def evaluate(self, data_loader):
        self.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in data_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def get_device(self):
        return self.device

    def summary(self):
        return str(self)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_output_shape(self):
        batch_size = 1
        dummy_input = torch.randn(batch_size, *self.conv1.in_shape)
        with torch.no_grad():
            output = self(dummy_input)
        return output.shape

    def to_device(self, device):
        self.to(device)

    def evaluate(self, data_loader):
        self.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in data_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total

    def __str__(self):
        return f"{type(self).__name__}(params={self.count_params()})"

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_valid_split(data_obj, prm):
    return data_obj.random_split(
        [int(0.8 * len(data_obj)), int(0.2 * len(data_obj))],
        torch.Generator().manual_seed(prm.get('seed', 42))
    )

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to_device(device)
    return model, device

def learn(model, train_data, prm):
    model.learn(train_data)

def get_learning_rate(model):
    return next(iter(model.optimizer.param_groups))['lr']

def evaluate(model, data_loader):
    return model.evaluate(data_loader)

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model.to(device)
    return model

def get_output_shape(model):
    batch_size = 1
    dummy_input = torch.randn(batch_size, *model.conv1.in_shape)
    return model.get_output_shape(dummy_input)

def count_params(model):
    return model.count_params()

def get_device(model):
    return model.get_device()

def summary(model):
    return model.summary()

def attach_data(model, data_obj, prm):
    train_data, valid_data = train_valid_split(data_obj, prm)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=prm.get('batch_size', 32), shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_data, batch_size=prm.get('batch_size', 32), shuffle=False)
    model, device = train_setup(model, prm)
    learn(model, train_loader, prm)
    return model, valid_loader, get_learning_rate(model)
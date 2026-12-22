import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def from_scratch(self, prm):
        self.train_setup(prm)
        return self

    def from_weights(self, weights_f):
        self.load_state_dict(torch.load(weights_f, map_location=self.device))
        return self.to(self.device)

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]['lr']

    def set_learning_rate(self, lr):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def validate(self, val_data):
        self.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_data:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total

    def train_setup_legacy(self, prm, train_data):
        self.train_setup(prm)
        self.learn(train_data)

    def get_best_acc(self, train_data, val_data):
        best_acc = 0.0
        lr = self.get_learning_rate()

        for epoch in range(10):
            self.train_setup_legacy(prm={'lr': lr, 'momentum': 0.9}, train_data=train_data)
            train_acc = self.validate(val_data=val_data)
            if train_acc > best_acc:
                best_acc = train_acc
                self.set_learning_rate(lr * 0.95)  # decay

        return best_acc

def get_best_acc(in_shape, out_shape, prm, train_data, val_data):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model.get_best_acc(train_data, val_data)

def train_setup(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    model.train_setup(prm)
    return model

def learn(model, prm, train_data):
    model.learn(train_data)

def count_params(model):
    return model.count_params()

def from_scratch(prm, in_shape, out_shape):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return train_setup(in_shape, out_shape, prm)

def from_weights(weights_f, in_shape, out_shape):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, {}, device)
    return model.from_weights(weights_f)

def get_learning_rate(model):
    return model.get_learning_rate()

def set_learning_rate(model, lr):
    model.set_learning_rate(lr)
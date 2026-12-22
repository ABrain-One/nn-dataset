import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_dropout(model, train_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    best_dropout = 0
    best_acc = 0

    for dropout in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        model.classifier[0] = nn.Dropout(p=dropout)
        model.to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])
        for epoch in range(10):
            model.train()
            for inputs, labels in train_data:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in train_data:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        acc = correct / total
        if acc > best_acc:
            best_acc = acc
            best_dropout = dropout

    return best_dropout

def generate_model(in_shape, out_shape, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    if in_channels == 3:
        in_channels = 3
        in_shape = (3, 32, 32)
    best_dropout = get_best_dropout(model, train_data, prm)
    prm['dropout'] = best_dropout
    prm['momentum'] = 0.9
    return model, count_params(model), prm

# Dummy train_data for shape consistency check (not used for training)
dummy_data = torch.randn(4, 3, 32, 32)
dummy_label = torch.randint(0, 10, (4,))
train_data = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(dummy_data, dummy_label),
    batch_size=32, shuffle=True
)
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # this should be 3 for RGB images
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

        self.to(device)
        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.dropout(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def get_archetypal_shape():
    return (3, 32, 32)

def get_flops(in_shape):
    batch_size = 1
    dummy_input = torch.randn(batch_size, *in_shape)
    net = Net(in_shape, out_shape=(10,), prm={}, device=torch.device('cpu'))
    return tuple(torch.nn.utils.parameters_to_vector(net.parameters()).numel())

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model

def get_train_data_transform():
    return nn.Sequential(
        nn.Pad(padding=(2, 2), fill=4),
        nn.RandomErasing(p=0.25)
    )

def get_train_data_loader(dataset, prm):
    batch_size = prm.get('batch_size', 128)
    shuffle = prm.get('shuffle', True)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def get_eval_data_transform():
    return nn.Sequential(
        nn.Pad(padding=(2, 2), fill=4)
    )

def get_eval_data_loader(dataset, prm):
    batch_size = prm.get('batch_size', 128)
    shuffle = prm.get('shuffle', False)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def get_eval_data_loader(dataset, prm):
    batch_size = prm.get('batch_size', 128)
    shuffle = prm.get('shuffle', False)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

def get_criterion():
    return nn.CrossEntropyLoss()

def get_optimizer(model, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    weight_decay = prm.get('weight_decay', 0.0005)
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

def get_learning_rate_scheduler(optimizer, prm):
    factor = prm.get('factor', 0.1)
    patience = prm.get('patience', 5)
    return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', factor=factor, patience=patience)

def get_train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = get_criterion()
    optimizer = get_optimizer(model, prm)
    scheduler = get_learning_rate_scheduler(optimizer, prm)
    model.to(device)
    return device, criterion, optimizer, scheduler

def train_model(model, train_data, prm):
    device, criterion, optimizer, scheduler = get_train_setup(model, prm)
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3)
        optimizer.step()
        scheduler.step(loss)
    return model

def validate_model(model, val_data, prm):
    device, criterion, _, _ = get_train_setup(model, prm)
    model.eval()
    total_correct = 0
    total_samples = 0
    for inputs, labels in val_data:
        inputs, labels = inputs.to(device), labels.to(device)
        with torch.no_grad():
            outputs = model(inputs)
        _, predicted = torch.max(outputs, 1)
        total_correct += (predicted == labels).sum().item()
        total_samples += labels.size(0)
    return total_correct / total_samples
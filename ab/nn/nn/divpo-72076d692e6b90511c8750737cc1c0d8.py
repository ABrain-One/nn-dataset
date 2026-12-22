import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def conv_block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override guidance
        self.num_classes = out_shape[0]
        self.conv1 = conv_block(self.in_channels, 32)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = conv_block(32, 64, stride=2)
        self.conv3 = conv_block(64, 128, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.maxpool(x)
        x = self.conv3(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_loader, val_loader, prm, device):
    model.train_setup(prm)
    for epoch in range(2):  # Tiny training loop for fast convergence
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            model.optimizer.zero_grad()
            outputs = model(inputs)
            loss = model.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=3)
            model.optimizer.step()
        if val_loader is not None:
            model.eval()
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    _, predicted = outputs.max(1)
                    correct = (predicted == labels).sum().item()
                    accuracy = correct / labels.size(0)
    return model

def learn_model(prm, device, train_data, val_data):
    in_shape = (3, 32, 32)  # Adheres to the override guidance
    out_shape = (10,)
    total_params = 0
    while total_params <= 500000:
        model = Net(in_shape, out_shape, prm, device)
        total_params = model.count_params()
        if total_params <= 500000:
            break
        in_shape = (in_shape[1] * 2, 16, 16)  # Downsample spatial dimensions
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=32)
    model = train_validate_model(model, train_loader, val_loader, prm, device)
    return model

def run(prm, device, train_data, val_data):
    model = learn_model(prm, device, train_data, val_data)
    return model
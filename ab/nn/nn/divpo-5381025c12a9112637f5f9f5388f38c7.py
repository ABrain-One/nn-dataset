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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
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

def build_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model

def check_shape_invariant():
    # Verify no shape-changing blocks (outputs shape[1] == 32)
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}
    model = build_model(in_shape, out_shape, prm)
    try:
        with torch.no_grad():
            data = torch.randn(1, *in_shape)
            output = model(data)
        assert output.shape[1] == out_shape[0]
    except AssertionError:
        return False
    return True

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def get_best_learning_rate(train_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_shape = (3, 32, 32)
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device)
    model.to(device)
    criteria = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
        weight_decay=prm.get('weight_decay', 0.0005)
    )
    early_stopping_patience = 2
    best_loss = float('inf')
    best_lr = prm.get('lr', 0.01)
    patience = 0
    for epoch in range(30):
        model.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        if (epoch + 1) % 2 == 0:
            with torch.no_grad():
                model.eval()
                valid_loss = 0.0
                for inputs, labels in train_data:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    loss = criteria(outputs, labels)
                    valid_loss += loss.item() * inputs.size(0)
                valid_loss /= len(train_data.dataset)
                if valid_loss < best_loss:
                    best_loss = valid_loss
                    best_lr = optimizer.param_groups[0]['lr']
                    patience = 0
                else:
                    patience += 1
                if patience >= early_stopping_patience:
                    break
            model.train()
    return best_lr

def get_model_complexity(in_shape):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    params = 32 * 3 * 3 * 32 * 3 * 3 + 32 * 32 * 32 + 1024 * 32 * 32 + 1024 + 32 * 32 * 32
    return params
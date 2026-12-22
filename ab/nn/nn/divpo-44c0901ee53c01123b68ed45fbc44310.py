import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, stride=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.fc1 = nn.Linear(512 * 6 * 6, 4096)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.fc2 = nn.Linear(4096, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool(x)
        x = self.relu(x)

        x = self.conv2(x)
        x = self.relu(x)

        x = self.conv3(x)
        x = self.relu(x)

        x = self.conv4(x)
        x = self.relu(x)

        x = self.avgpool(x)
        x = x.flatten(1)

        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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

parameters = {
    'lr': 0.01,
    'momentum': 0.9,
    'dropout': 0.5,
    'weight_decay': 0.0005
}

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def learn(train_data, model):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.learn(train_data)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout', 'weight_decay'}

def get_model(in_shape, out_shape, prm):
    cls = Net
    _, channels, height, width = in_shape
    in_channels = channels
    if isinstance(in_channels, int):
        in_channels = in_channels
    elif isinstance(in_channels, torch._TensorBase):
        in_channels = in_channels.dim()
    else:
        in_channels = 3
    assert in_channels in [1, 3], "in_channels should be 1 or 3"
    if in_channels == 1:
        cls = cls[0]
    assert isinstance(cls, nn.Module), "cls should be an nn.Module"
    assert callable(cls), "cls should be a class or a callable"
    model = cls(in_shape, out_shape, prm, device=torch.device('cpu'))
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert total_params <= 500000, "Total parameters must be <= 500000"
    return model

# Example usage:
# model = get_model((3, 32, 32), (10,), {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.5, 'weight_decay': 0.0005})
# model.to('cpu')
# train_data = torch.utils.data.DataLoader(...)
# for inputs, labels in train_data:
#     learn(inputs, labels, model)
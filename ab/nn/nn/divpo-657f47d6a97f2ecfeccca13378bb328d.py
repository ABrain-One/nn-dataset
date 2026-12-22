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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.features = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(64 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(in_shape, prm, device):
    model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    in_channels = in_shape[1]
    best_params = 500000
    best_channels = None

    for channels in [16, 32, 64]:
        model.features[0] = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
        model.features[3] = nn.Conv2d(channels, 64, kernel_size=3, padding=1)
        params = count_params(model)
        if params <= best_params:
            best_params = params
            best_channels = channels
        model = Net(in_shape, out_shape=(10,), prm=prm, device=device)

    return best_channels

def create_model(in_shape, out_shape, prm, device):
    in_channels = in_shape[1] if len(in_shape) == 4 else 3
    best_channels = get_best_channels((in_channels, 32, 32), prm, device)
    model = Net(in_shape, out_shape, prm, device)
    model.features[0] = nn.Conv2d(in_channels, best_channels, kernel_size=3, padding=1)
    model.features[3] = nn.Conv2d(best_channels, 64, kernel_size=3, padding=1)
    assert count_params(model) <= 500000
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}
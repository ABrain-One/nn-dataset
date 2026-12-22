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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.features = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def calculate_num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(in_shape, prm, device):
    model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    train_data = [(torch.rand(2, 3, 32, 32), torch.zeros(2, dtype=torch.long))]
    model.train_setup(prm)
    initial_params = calculate_num_params(model)
    best_channels = None
    best_error = 1.0
    for channels in [16, 32, 64, 128]:
        model.features[0][0] = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        model.features[0][3] = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, padding=1)
        current_params = calculate_num_params(model)
        if current_params > initial_params:
            error = 1.0
        else:
            error = float('inf')
            try:
                model.learn(train_data)
                error = sum(p.grad.abs().sum().item() for p in model.parameters() if p.requires_grad)
            except RuntimeError:
                pass
        if error < best_error:
            best_error = error
            best_channels = channels
    return best_channels

def get_model(in_shape, out_shape, prm, device):
    best_channels = get_best_channels(in_shape, prm, device)
    return Net(in_shape, out_shape, prm, device)

def supported_hyperparameters():
    return {'lr', 'momentum'}
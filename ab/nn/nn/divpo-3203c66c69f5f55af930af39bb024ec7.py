import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(dataset):
    # Use dataset[0][0] to get the first batch's input shape (C, H, W)
    # In this case, we need to convert it to (H, W, C) for PyTorch
    return dataset[0][0].permute(1, 2, 0).shape

def learn(net, train_data):
    net.learn(train_data)

def make_model(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    prm = {'lr': 0.01, 'momentum': 0.9}  # Placeholder for validation purposes
    net, _ = train_setup(net, prm)
    return net

def count_params(net):
    return net.count_params()

def get_learning_rate(net):
    return net.optimizer.param_groups[0]['lr']

def get_momentum(net):
    return net.optimizer.param_groups[0]['momentum']

def get_dropout(net):
    for layer in net.modules():
        if isinstance(layer, nn.Dropout):
            return layer.p
    return None

def evaluate_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def objective(trial, in_shape, out_shape, train_data):
    params = {
        'lr': trial.suggest_loguniform('lr', 1e-5, 1e-1),
        'momentum': trial.suggest_uniform('momentum', 0.5, 0.999),
        'weight_decay': trial.suggest_loguniform('weight_decay', 1e-6, 1e-2) if trial.should_prune() else 0.0005
    }

    max_depth = trial.suggest_int('max_depth', 1, 3)
    num_channels = trial.suggest_int('num_channels', 16, 64)
    drop_rate = trial.suggest_float('drop_rate', 0.0, 0.5) if trial.should_prune() else 0.2

    model = Net(
        in_shape=in_shape,
        out_shape=out_shape,
        prm=params,
        device=torch.device('cuda')
    )

    model_size = count_params(model)
    if model_size > 500000:
        return 0.0  # Prune the trial if the model size exceeds the limit

    # Prepare the dataset for training
    train_dataset = torch.utils.data.Subset(train_data, indices=range(len(train_data) // 2))
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Train the model
    train_setup(model, params)
    learn(model, train_loader)

    # Evaluate the model
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=32)
    accuracy = evaluate_model(model, test_loader)

    return accuracy
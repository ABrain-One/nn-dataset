import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        self.num_classes = out_shape[0]
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.dropout_prob = prm.get('dropout', 0.3)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=self.dropout_prob),
            nn.Linear(64 * 6 * 6, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def get_penalty(self):
        return sum(p.abs().sum() for p in self.parameters())

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net.features, net.classifier, net.optimizer, device

def learn(data_loader):
    for inputs, labels in data_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = classifier(features(inputs))
        loss = cross_entropy(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=3)
        optimizer.step()
    return net

def get_penalty(net):
    return sum(p.abs().sum() for p in net.parameters())

def in_channels_from_shape(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_model_size(net):
    return sum(p.numel() for p in net.parameters())

def design_model(in_shape, out_shape, prm):
    in_channels = in_channels_from_shape(in_shape)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bound_params = sum(p.numel() for p in net.parameters())

    # Design loop (up to 5 attempts to stay under the parameter limit)
    for _ in range(5):
        net = Net(in_shape, out_shape, prm, device)
        if get_model_size(net) > bound_params:
            raise ValueError("Model size exceeds the limit.")

        train_data = torch.utils.data.DataLoader(
            torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                         transform=torchvision.transforms.ToTensor()),
            batch_size=32, shuffle=True)
        try:
            learn(train_data)
        except RuntimeError:
            continue  # Retry with a smaller model if training fails

        return net

def run_training_pass(net, cross_entropy, features, classifier, optimizer):
    device = next(net.parameters()).device
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = classifier(features(inputs))
        loss = cross_entropy(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=3)
        optimizer.step()

# Entry point: design and return the final model
def exploit_collateral(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **{k: v for k, v in prm.items() if k in supported_hyperparameters()}
    }
    net = design_model(in_shape, out_shape, prm)
    cross_entropy = nn.CrossEntropyLoss().to(next(net.parameters()).device)
    features, classifier = nn.Sequential(), nn.Sequential()
    for module in net.children():
        if isinstance(module, nn.Sequential) and len(list(module.children())) == 0:
            if isinstance(module, nn.modules.container.Sequential) and not isinstance(module, nn.Sequential):
                features = module
            elif len(list(module.children())) == 0:
                classifier = module
    optimizer = torch.optim.SGD(
        net.parameters(),
        lr=prm['lr'],
        momentum=prm['momentum'],
        weight_decay=prm.get('weight_decay', 0.0005)
    )

    # Perform a training pass to ensure the model is trainable
    train_data = torch.utils.data.DataLoader(
        torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                     transform=torchvision.transforms.ToTensor()),
        batch_size=32, shuffle=True)
    run_training_pass(net, cross_entropy, features, classifier, optimizer)
    return net
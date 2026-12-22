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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.features = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        self.train_setup(prm)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = self.features(x)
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

def run_training_loop(model, train_data, val_data, prm):
    device = torch.device('cpu')
    model.train_setup(prm)
    for epoch in range(1):  # dummy value, since we're just checking shape
        model.learn(train_data)
        with torch.no_grad():
            correct = 0
            total = 0
            for images, labels in val_data:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
    return model

def tune_hyperparameters(hyperparameters, in_shape, out_shape, prm, train_data, val_data):
    best_loss = float('inf')
    best_prm = {}
    for hp_name, hp_values in hyperparameters.items():
        for hp_value in hp_values:
            new_prm = {**prm, hp_name: hp_value}
            model = Net(in_shape, out_shape, new_prm, device='cpu')
            try:
                model = run_training_loop(model, train_data, val_data, new_prm)
                loss = float(model.criteria[0].weight.abs().sum())
                if loss < best_loss:
                    best_loss = loss
                    best_prm = new_prm
            except Exception as e:
                print(f"Exception during hyperparameter tuning for {hp_name}={hp_value}: {e}")
                continue
    return best_prm

def train_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005
    }

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.Compose([torchvision.transforms.RandomCrop(32, padding=4), torchvision.transforms.RandomHorizontalFlip(), torchvision.transforms.ToTensor(), torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])), batch_size=32, shuffle=True, num_workers=2)
    val_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.Compose([torchvision.transforms.ToTensor(), torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))])), batch_size=32, shuffle=False, num_workers=2)

    in_shape = (3, 32, 32)
    out_shape = (10,)
    hyperparameters = {
        'lr': [0.01, 0.001],
        'momentum': [0.9, 0.8],
        'weight_decay': [0.0005, 0.0001]
    }

    best_prm = tune_hyperparameters(hyperparameters, in_shape, out_shape, prm, train_data, val_data)

    model = Net(in_shape, out_shape, best_prm, device)
    return model

def export_model(model):
    return model.to_torchscript()

# Entry point: define and return the final model
def create_model(in_shape, out_shape, prm):
    model = train_model(in_shape, out_shape, prm)
    return export_model(model)
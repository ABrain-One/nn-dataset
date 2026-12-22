import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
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
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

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
            self.optimizer.step()

    def summary(self):
        return dict(
            params=sum(p.numel() for p in self.parameters() if p.requires_grad),
            input_shape=(3, 32, 32),
            forward_shape=(None, 32, 32)
        )

    def export(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(), path + '/exported.pth')
        with open(path + '/structure.txt', 'w') as f:
            f.write(str(self))
        with open(path + '/hyperparams.txt', 'w') as f:
            for param, value in self.named_parameters():
                if value.requires_grad:
                    f.write(f'{param}\t{value.item()}\n')
            f.write(f'lr\t{self.criteria[0].weight_decay}\n')
            f.write(f'momentum\t{self.optimizer.state_dict()["momentum"]}\n')

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def get_train_data_cifar10(bs):
    return torch.utils.data.DataLoader(
        torchvision.datasets.CIFAR10(root='./data', train=True, download=True,
                                     transform=torchvision.transforms.Compose([
                                         torchvision.transforms.RandomHorizontalFlip(),
                                         torchvision.transforms.RandomCrop(32, padding=4),
                                         torchvision.transforms.ToTensor(),
                                         torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                                     ])),
        batch_size=bs, shuffle=True, num_workers=2
    )

def get_val_data_cifar10(bs):
    return torch.utils.data.DataLoader(
        torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                     transform=torchvision.transforms.Compose([
                                         torchvision.transforms.ToTensor(),
                                         torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
                                     ])),
        batch_size=bs, shuffle=False, num_workers=2
    )

def train_model(model, train_data, val_data, prm):
    model, device = train_setup(model, prm)
    for epoch in range(prm.get('epochs', 10)):
        model.learn(train_data)
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_data:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        print(f'Epoch {epoch + 1}: Accuracy {correct / total}')
    return model

def create_model(in_shape, out_shape, prm):
    return Net(in_shape, out_shape, prm, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

def get_best_hyperparameters(trial_results):
    return sorted(trial_results, key=lambda r: r['val_acc'])[-1]['hyperparameters']

def run_trial(trial_id, trial_data, prm_space, device):
    prm = {k: v[0] if isinstance(v, list) else v for k, v in prm_space.items()}
    prm['trial_id'] = trial_id
    model = create_model(in_shape=(3, 32, 32), out_shape=(10,), prm=prm)
    train_data = get_train_data_cifar10(bs=32)
    val_data = get_val_data_cifar10(bs=32)
    best_val_acc = 0
    for _ in range(3):  # limit to 3 trials to respect edge constraints
        prm['lr'] = trial_data['lr']
        prm['momentum'] = trial_data['momentum']
        model = train_model(model, train_data, val_data, prm)
        _, val_acc = model.export('./model_export')
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_hyperparameters = {k: v for k, v in prm.items() if k in {'lr', 'momentum'}}
    return best_hyperparameters

def hyperparameter_search(prm_space, max_trials, device):
    best_trial_results = []
    for trial_id in range(max_trials):
        trial_data = {
            'lr': trial_space['lr'],
            'momentum': trial_space['momentum']
        }
        best_hyperparameters = run_trial(trial_id, trial_data, prm_space, device)
        best_trial
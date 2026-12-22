import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # follow the override instruction
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_structure(self):
        return [(n, k) for n, k in self.named_children()]

    def get_weight_decay_groups(self):
        no_decay = ['bias', 'bn']
        l1_decay = sum(
            [(lambda n, p: n not in no_decay and p.requires_grad) for n, p in self.named_parameters()],
            []
        )
        l2_decay = sum(
            [(lambda n, p: n in no_decay or not p.requires_grad) for n, p in self.named_parameters()],
            []
        )
        return l1_decay, l2_decay

    def get_optimizer(self, prm):
        l1_decay, l2_decay = self.get_weight_decay_groups()
        opt_l1 = torch.optim.SGD(l1_decay, lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
        opt_l2 = torch.optim.SGD(l2_decay, lr=prm.get('lr', 0.01) * 10, momentum=prm.get('momentum', 0.9))
        return opt_l1, opt_l2

    def get_lr_scheduler(self, prm):
        opt_l1, opt_l2 = self.get_optimizer(prm)
        lr_scheduler_l1 = torch.optim.lr_scheduler.StepLR(opt_l1, step_size=10, gamma=0.9)
        lr_scheduler_l2 = torch.optim.lr_scheduler.StepLR(opt_l2, step_size=10, gamma=0.9)
        return lr_scheduler_l1, lr_scheduler_l2

    def get_transform(self):
        return torchvision.transforms.Compose([
            torchvision.transforms.RandomCrop(32, padding=4),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])

    def get_dataset(self, prm):
        data_dir = './data'
        train_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True, transform=self.get_transform())
        test_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True, transform=torchvision.transforms.ToTensor())
        return train_dataset, test_dataset

    def fit(self, prm):
        train_dataset, _ = self.get_dataset(prm)
        train_data = DataLoader(train_dataset, batch_size=prm.get('batch_size', 64), shuffle=True)
        self.train_setup(prm)
        lr_scheduler_l1, lr_scheduler_l2 = self.get_lr_scheduler(prm)

        for epoch in range(prm.get('epochs', 100)):
            self.learn(train_data)
            if lr_scheduler_l1 is not None:
                lr_scheduler_l1.step()
            if lr_scheduler_l2 is not None:
                lr_scheduler_l2.step()

            if epoch % 10 == 0:
                test_dataset = self.get_dataset(prm)[1]
                test_loader = DataLoader(test_dataset, batch_size=prm.get('batch_size', 64))
                self.evaluate(test_loader)

    def evaluate(self, data_loader):
        self.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in data_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total

    def summary(self):
        return self.get_structure()

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_pipeline(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model, in_shape, out_shape, prm
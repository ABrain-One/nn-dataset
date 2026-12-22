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
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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

    def get_serialized_size(self):
        return sum(p.data.numel() for p in self.parameters() if p.requires_grad) * 4 + 4

    def to_edge_friendly(self):
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.momentum = 0.01
        return self

    def get_input_resolution(self):
        return (32, 32)

    def get_output_resolution(self):
        return (6, 6)

    def get_hyperparameters(self):
        return {'lr': 0.01, 'momentum': 0.9}

    def get_learning_rate(self):
        return self.criteria[0].lr

    def set_learning_rate(self, lr):
        self.optimizer.param_groups[0]['lr'] = lr

    def get_momentum(self):
        return self.optimizer.momentum

    def set_momentum(self, momentum):
        self.optimizer.momentum = momentum

    def get_dropout(self):
        return self.classifier[0].p

    def set_dropout(self, dropout):
        self.classifier[0].p = dropout

    def get_weight_decay(self):
        return 0.001

    def set_weight_decay(self, weight_decay):
        for param in self.parameters():
            param.requires_grad = False
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.get_learning_rate(),
            momentum=self.get_momentum(),
            weight_decay=weight_decay
        )
        for param in self.parameters():
            param.requires_grad = True

    def get_compile_config(self):
        return {'batch_size': 32, 'shuffle': True}

    def get_training_data(self, data_path):
        transform = nn.Sequential(
            nn.RandomErasing(p=0.25),
            nn.RandomAffine(degrees=(-10, 10), translate=(0.1, 0.1), scale=(0.9, 1.1)),
            nn.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1)
        )
        dataset = torchvision.datasets.CIFAR10(root=data_path, train=True, download=True, transform=transform)
        return torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)

    def get_evaluation_data(self, data_path):
        transform = nn.Sequential(
            nn.Resize((32, 32)),
            nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
        )
        dataset = torchvision.datasets.CIFAR10(root=data_path, train=False, download=True, transform=transform)
        return torch.utils.data.DataLoader(dataset, batch_size=32)

    def validate(self, data_path):
        self.eval()
        criterion = nn.CrossEntropyLoss().to(self.device)
        dataset = self.get_evaluation_data(data_path)
        total_loss, total_correct = 0.0, 0
        with torch.no_grad():
            for inputs, labels in dataset:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self(inputs)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * inputs.size(0)
                total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        avg_loss = total_loss / len(dataset.dataset)
        accuracy = total_correct / len(dataset.dataset)
        return avg_loss, accuracy

    def train_for_epochs(self, data_path, prm, epochs=1):
        self.train_setup(prm)
        for epoch in range(epochs):
            self.learn(self.get_training_data(data_path))
            avg_loss, accuracy = self.validate(data_path)
            print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.4f}')
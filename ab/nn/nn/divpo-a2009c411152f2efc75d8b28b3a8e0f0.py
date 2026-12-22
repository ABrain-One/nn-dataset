import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the overridden shape guidance
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.build_model()

    def build_model(self):
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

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
            momentum=self.momentum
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_loop(model, prm, train_data, device):
    model.train_setup(prm)
    model.learn(train_data)

def learn_and_evaluate(model, prm, train_data, test_data, device):
    train_loop(model, prm, train_data, device)
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, labels in test_data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        accuracy = correct / total
    return accuracy

def run(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    prm['batch_size'] = 32
    prm['epochs'] = 1
    in_shape_for_summary = (32, in_channels, 32, 32) if len(in_shape) == 4 else (32, in_channels, 32, 32, 32)
    dummy_input = torch.randn(in_shape_for_summary)
    total_params = model.count_params()
    print(f"Total Parameters: {total_params}")
    summary = torchinfo.summary(model, input_data=dummy_input, verbose=0, batch_dim=0)
    print(summary)
    train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor())
    test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.ToTensor())
    train_data_loader = torch.utils.data.DataLoader(dataset=train_dataset, batch_size=prm['batch_size'], shuffle=True)
    test_data_loader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=prm['batch_size'], shuffle=False)
    initial_accuracy = learn_and_evaluate(model, prm, train_data_loader, test_data_loader, device)
    print(f"Initial Test Accuracy: {initial_accuracy}")
    prm['lr'] = 0.001
    prm['momentum'] = 0.9
    new_params = model.train_setup(prm)
    print(f"New Learning Rate: {prm['lr']}")
    print(f"New Momentum: {prm['momentum']}")
    new_total_params = model.count_params()
    print(f"New Total Parameters: {new_total_params}")
    return new_total_params
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(1, blocks):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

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
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

def get_train_transform(image_size):
    return nn.Sequential(
        nn.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        nn.RandomHorizontalFlip(),
        nn.RandomGrayscale(p=0.2),
        nn.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        nn.ToTensor(),
        nn.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    )

def get_test_transform(image_size):
    return nn.Sequential(
        nn.Resize(image_size),
        nn.CenterCrop(image_size),
        nn.ToTensor(),
        nn.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    )

def synthesize_data(dataset, transform, batch_size):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=lambda x: (transform(x[0]), torch.tensor(x[1]))
    )

def train_setup(net, prm, device):
    net.train_setup(prm)
    net.to(device)

def fit_one_epoch(net, train_data, val_data, prm, device):
    train_loader = synthesize_data(train_data, get_train_transform(32), prm['batch_size'])
    val_loader = synthesize_data(val_data, get_test_transform(32), prm['batch_size'])
    net.train()
    for epoch in range(prm['epochs']):
        net.learn(train_loader)
        val_loss, val_accuracy = validate(net, val_loader, device)
        print(f'Epoch {epoch+1}/{prm["epochs"]} - Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}')
    torch.save(net.state_dict(), 'best_model.pth')

def validate(net, data_loader, device):
    net.eval()
    total_correct = 0
    total_loss = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = net(images)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total_correct += (predicted == labels).sum().item()
    avg_loss = total_loss / len(data_loader.dataset)
    avg_accuracy = total_correct / len(data_loader.dataset)
    return avg_loss, avg_accuracy

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model

def get_hyperparameters():
    return {'lr': [0.01, 0.001], 'momentum': [0.9, 0.8]}
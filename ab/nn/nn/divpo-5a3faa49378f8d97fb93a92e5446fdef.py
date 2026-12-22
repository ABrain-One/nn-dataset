import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Follow the provided guide for input channels
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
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
        
        self._initialize_weights()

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.constant_(module.bias, 0)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_valid_data_loaders(prm, device):
    transform_train = nn.Sequential(
        nn.Upsample((32, 32), mode='bilinear', align_corners=False),
        nn.Normalize(0.4914, 0.2470),
        nn.RandomErasing(p=0.25, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0.4914)
    )
    dataset_train = torchvision.datasets.CIFAR10(root='../../data', train=True, download=True, transform=transform_train)
    train_data = torch.utils.data.DataLoader(dataset_train, batch_size=prm.get('batch_size', 128), shuffle=True, num_workers=2)
    
    transform_test = nn.Sequential(
        nn.Normalize(0.4914, 0.2470),
    )
    dataset_valid = torchvision.datasets.CIFAR10(root='../../data', train=False, download=True, transform=transform_test)
    valid_data = torch.utils.data.DataLoader(dataset_valid, batch_size=prm.get('batch_size', 128), shuffle=False, num_workers=2)
    return train_data, valid_data

def train(model, train_data, valid_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    best_acc = 0.0
    for epoch in range(prm.get('epochs', 100)):
        model.learn(train_data)
        acc = validate(model, valid_data, device, prm)
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), 'best_model.pth')
        print(f'Epoch {epoch + 1}, Accuracy: {acc}%')
    print('Best Accuracy: %.3f' % best_acc)
    return best_acc

def validate(model, data_loader, device, prm):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total

def get_learnable_params(model):
    return [param for param in model.parameters() if param.requires_grad]

def closest_shape(ratio, product, max_channels):
    max_area = max_channels * 32 * 32  # max pixels
    min_area = 16 * 16  # min pixels
    area = int(max_area * ratio)
    min_side = int(min_area ** 0.5)
    max_side = int(max_area ** 0.5)
    side = sorted([min_side, max_side])
    channels = sorted([1, 3, 9, 32, max_channels])
    possible = sorted([a * b for a in side for b in channels if a * b <= area and a * b >= min_area])
    best = max(possible) if possible else 0
    out_channels = round(best / 32)
    height = round(best ** 0.5)
    width = round(best / height)
    return (out_channels, height, width)

def calculate_macs(conv_layer):
    in_channels, out_channels, kernel_size = conv_layer.in_channels, conv_layer.out_channels, conv_layer.kernel_size
    return in_channels * out_channels * kernel_size[0] * kernel_size[1]

def design_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    max_params = prm.get('weight_decay', 500000)
    in_channels, in_size = in_shape if len(in_shape) == 3 else (3, in_shape[1:])
    product = in_channels * in_size[0] * in_size[1]
    channel_ratio = 32 / in_channels
    shape = closest_shape(channel_ratio, product, in_channels)
    in_channels = shape[0]
    in_size = (in_channels, shape[1], shape[2])
    candidate = Net
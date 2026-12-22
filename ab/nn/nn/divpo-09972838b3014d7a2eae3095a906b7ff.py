import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, val_data, prm, device):
    model.train_setup(prm)
    best_val_acc = 0.0
    for epoch in range(prm.get('epochs', 100)):
        model.learn(train_data)

        model.eval()
        total_correct = 0
        total_samples = 0
        with torch.no_grad():
            for inputs, labels in val_data:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs, 1)
                total_correct += (predicted == labels).sum().item()
                total_samples += labels.size(0)
        val_acc = total_correct / total_samples
        print(f'Epoch {epoch+1}/{prm.get("epochs", 100)}, Val Acc: {val_acc:.4f}')

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_model.pth')
    return best_val_acc

def generate_unique_name():
    return 'fast_simple_block3_in1_' + ''.join(map(str, sorted(set(map(int, prm)))))

def run(in_shape, out_shape, prm, temp_dir):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prm = {k: prm[k] if isinstance(prm[k], (int, float)) else 0.1 for k in {'lr', 'momentum', 'epochs'}}
    name = generate_unique_name()
    print(f'Training {name} for 100 epochs')
    prm['epochs'] = 100

    # Compute maximum number of parameters based on the limit and the given structure
    block_depth = 3  # Given in the block definition
    in_channels = in_shape[1]  # channels-first (C, H, W)
    num_classes = out_shape[0]
    params_limit = 500000

    # Estimate maximum channels based on the parameter limit and the given block
    max_channels = (params_limit / (2 * 32 * 6 * 6)) ** (1 / (block_depth * 2))
    max_channels = min(max_channels, 128)  # Cap the channels to avoid exceeding the parameter limit

    # Design the model around the computed maximum channels
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
    channels = [int(max_channels * 2 ** (i % (block_depth - 1))) for i in range(block_depth)]
    channels = [in_channels] + channels + [num_classes]

    # Define the model structure based on the computed channels
    model_parts = []
    for i in range(block_depth):
        in_channels = channels[i]
        out_channels = channels[i + 1]
        model_parts.append(Block(in_channels, out_channels))

    model_parts.append(nn.AdaptiveAvgPool2d((6, 6)))
    model_parts.append(nn.Flatten())
    model_parts.append(nn.Linear(6 * 6 * channels[-2], num_classes))

    model = nn.Sequential(*model_parts).to(device)
    model.to(device)

    # Generate a unique name for the model based on the channels and block depth
    channel_str = ''.join(map(str, channels))
    block_str = str(block_depth)
    name = f'fast_simple_block{block_str}_in{channel_str}_{num_classes}c'
    print(f'Training {name} for 100 epochs')

    # Define the optimizer and loss function
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    loss_fn = nn.CrossEntropyLoss()

    # Prepare data loaders
    train_dataset = torchvision.datasets.CIFAR10(root=temp_dir, train=True, download=True, transform=torchvision.transforms.ToTensor())
    val_dataset = torchvision.datasets.CIFAR
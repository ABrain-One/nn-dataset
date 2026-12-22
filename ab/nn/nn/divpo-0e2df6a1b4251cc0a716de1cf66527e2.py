import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expand_ratio=1):
        super().__init__()
        self.use_res_connect = stride == 1 and in_channels == out_channels
        hidden_dim = int(in_channels * expand_ratio)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, expand_ratio=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=2, expand_ratio=6),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=2, expand_ratio=6),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes),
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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005),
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

# Generate a unique name for the dataset class
dataset_name = 'CIFAR10ChannelsFirst'

# Define the dataset class
class _CIFAR10ChannelsFirst(torch.utils.data.Dataset):
    def __init__(self, data, targets):
        self.data = data
        self.targets = targets

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        # Channels-first conversion: (C, H, W) -> (H, W, C)
        img = img.t()
        return img, target

    def __len__(self):
        return len(self.data)

# This function will be called by the evaluator to load the dataset
def load_data(prm):
    # Use the standard torchvision.datasets.CIFAR10 to load the data
    # Then convert it to channels-first format (C, H, W)
    train_dataset = torchvision.datasets.CIFAR10(
        root=prm['data_dir'],
        train=True,
        download=True,
        transform=transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
        ])
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=prm['data_dir'],
        train=False,
        download=True,
        transform=transforms.Compose([
            transforms.ToTensor(),
        ])
    )

    # Convert to channels-first format
    train_dataset = _CIFAR10ChannelsFirst(train_dataset.data, train_dataset.targets)
    test_dataset = _CIFAR10ChannelsFirst(test_dataset.data, test_dataset.targets)

    return train_dataset, test_dataset

# Define the expected input shape (channels-first)
in_shape = (3, 32, 32)

# Define the output shape (number of classes)
out_shape = (10,)

# Choose a random example from the training set to compute the number of parameters
# This is an arbitrary choice, and the actual number of parameters may vary
# due to the structure of the generated network.
example_input = torch.randn(1, *in_shape)
net = Net(in_shape, out_shape, {'lr': 0.01, 'momentum': 0.9}, torch.device('cpu'))
total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
print(f"Total params: {total_params}")
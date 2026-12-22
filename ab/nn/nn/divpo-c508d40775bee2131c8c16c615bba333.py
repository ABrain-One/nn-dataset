import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]['lr']

    def set_hyperparameters(self, prm):
        self.optimizer.param_groups[0].update(lr=prm.get('lr', self.get_learning_rate()))
        self.optimizer.param_groups[0].update(momentum=prm.get('momentum', 0.9))
        self.criteria[0] = nn.CrossEntropyLoss().to(self.device)

    def to_device(self, device):
        self.device = device
        self.to(device)

    def get_input_resolution(self):
        # This is the only part where we can use in_shape, which is provided as (batch, channels, height, width)
        return (32, 32)  # This is a placeholder for the actual input resolution

def get_train_transform(input_shape, random_resized_crop_size):
    in_channels, in_height, in_width = input_shape
    return nn.Sequential(
        nn.Pad(padding=(4, 4, 4, 4), fill=0),
        nn.RandomResizedCrop(size=random_resized_crop_size, scale=(0.8, 1.0)),
        nn.RandomHorizontalFlip(),
        nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    )

def get_val_transform(input_shape):
    in_channels, in_height, in_width = input_shape
    return nn.Sequential(
        nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    )

def fetch_dataset(prm):
    root = prm.get('data_dir', '.')
    train_dataset = torchvision.datasets.CIFAR10(
        root=root, train=True, download=True,
        transform=get_train_transform(input_shape=(3, 32, 32), random_resized_crop_size=(28, 28))
    )
    val_dataset = torchvision.datasets.CIFAR10(
        root=root, train=False, download=True,
        transform=get_val_transform(input_shape=(3, 32, 32))
    )
    return train_dataset, val_dataset

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.to_device(device)
    net.train_setup(prm)
    train_data, _ = fetch_dataset(prm)
    train_loader = torch.utils.data.DataLoader(
        dataset=train_data,
        batch_size=prm.get('batch_size', 32),
        shuffle=True,
        num_workers=2
    )
    return net, train_loader, device

def train_loop(net, criterion, optimizer, train_data, device):
    net.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def train(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net, train_loader, device = train_setup(net, prm)
    optimizer = net.optimizer
    criterion = net.criteria[0]
    for epoch in range(prm.get('epochs', 10)):
        train_loop(net, criterion, optimizer, train_loader, device)
        print(f'Epoch {epoch+1}/{prm.get("epochs", 10)} - Loss: {criterion.item():.4f}')
    return net

def get_model_complexity_info(model, input_size, as_strings=True, print_per_layer_stat=True, as_minutes=False):
    input_size = (3, 32, 32)
    dummy_input = torch.randn(input_size)
    torch.cuda.reset_max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    model(dummy_input)
    max_memory_allocated = torch.cuda.max_memory_allocated() / 1024 / 1024
    peak_memory_stats = torch.cuda.max_memory_allocated() / 1024 / 1024

    if as_strings:
        max_memory_str = "{:.02f} MB".format(max_memory_allocated)
        peak_memory_str = "{:.02f} MB".format(peak_memory_stats)
        total_macs_str = "{:.02f} M".format(model.total_macs / 1e6)

        if print_per_layer_stat:
            print("Max memory allocated: " + max_memory_str)
            print("Peak memory allocated: " + peak_memory_str)
        else:
            return max_memory_str, peak_memory_str, total_macs_str

def validate(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.to_device(device)
    net.eval()
    val_dataset, _ = fetch_dataset(prm)
    val
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv1(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 64, stride=1),
            Block(64, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            Block(128, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, stride=1),
            Block(256, 256, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, stride=1),
            Block(512, 512, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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

# This is the first time we're creating the in_shape parameter, so we'll define it based on the CIFAR-10 dataset.
# The expected format is (batch, channels, height, width), which for CIFAR-10 will be (3, 32, 32).
# We'll create a dummy input tensor to ensure it's in the correct format.
def __data_loader__(train_data):
    import torchvision.transforms as transforms
    import torchvision.datasets as datasets
    from torch.utils.data import DataLoader

    cifar_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    cifar_train = datasets.CIFAR10(root='./data', train=True, download=True, transform=cifar_transform)
    train_loader = DataLoader(cifar_train, batch_size=32, shuffle=True)

    # Generate a dummy input to ensure it's in the correct format (batch, channels, height, width)
    dummy_input = next(iter(train_loader))[0]
    in_shape = (dummy_input.shape[0], dummy_input.shape[1], dummy_input.shape[2], dummy_input.shape[3])

    return in_shape

# This function will be called at the start of the training run, and it should return the correct in_shape tuple.
def get_in_shape():
    in_shape = (3, 32, 32)
    return in_shape

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(get_in_shape(), (10,), prm, device)
    return model

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}
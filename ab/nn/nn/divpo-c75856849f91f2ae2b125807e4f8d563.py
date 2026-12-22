import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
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

# Generate the requested in_shape value based on the edge-friendly channel-first (C, H, W) format:
def get_edge_in_shape(input_shape, device):
    # Since the evaluator passes in_shape as (batch, channels, height, width),
    # derive the channel count from the input shape, and ensure it's 3 for edge-friendly RGB input.
    channels = input_shape[1]
    if channels not in [1, 3]:  # Ensure RGB channels are present
        channels = 3
        input_shape = (input_shape[0], channels, input_shape[2], input_shape[3])
    return input_shape

def synthesize_dataset(dataset):
    # Edge-friendly transforms (no torchvision.transforms.Normalize)
    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2023, 0.1994, 0.2010]
    edge_transforms = [
        nn.AdaptiveAvgPool2d((32, 32)),  # downsample to 32x32
        nn.BatchNorm2d(3),  # edge-friendly batchnorm
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),  # edge-friendly dropout
        nn.MaxPool2d(kernel_size=2, stride=2)  # max-pooling to 16x16
    ]
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        transforms=nn.Sequential(
            *edge_transforms,
            nn.AdaptiveAvgPool2d((6, 6)),  # downsample to 6x6
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 500000)  # use up to 500000 params
        )
    )

def train_with_dataset(model, dataset, prm):
    device = torch.device('cpu')
    model.train_setup(prm)
    edge_in_shape = get_edge_in_shape(dataset.dataset.data.size(), device)
    model.in_shape = edge_in_shape
    edge_dataset = synthesize_dataset(dataset)
    model.learn(edge_dataset)

def run():
    dataset = torch.utils.data.DataLoader(
        torchvision.datasets.CIFAR10(root='.', train=True, download=True),
        batch_size=32, shuffle=True, num_workers=2
    )
    prm = {'lr': 0.01, 'momentum': 0.9}
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device='cpu')
    train_with_dataset(model, dataset, prm)
    return model

if __name__ == '__main__':
    run()
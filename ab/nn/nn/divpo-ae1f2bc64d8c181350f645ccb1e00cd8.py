import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)  # clip gradient norms to prevent explosion
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_val_split(dataset):
    # Use this function to split the dataset into train and val
    # You may need to implement it if your dataset object doesn't already have a train_set attribute
    # For example:
    # def train_val_split(dataset):
    #     train_size = int(0.8 * len(dataset))
    #     val_size = len(dataset) - train_size
    #     train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])
    #     return train_set, val_set
    return dataset

def get_dataset(prm):
    # Implement the dataset loading logic here
    # Use prm to pass any required parameters (e.g. data_path)
    # For example, you might load a dataset from a file with:
    #     transform = torchvision.transforms.Compose([
    #         torchvision.transforms.ToTensor(),
    #         torchvision.transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    #     ])
    #     dataset = torchvision.datasets.CIFAR10(root=prm['data_path'], train=True, download=True, transform=transform)
    #     return dataset
    return None  # placeholder, replace with actual implementation

def get_device(prm):
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_setup(net, prm):
    device = get_device(prm)
    net.train_setup(prm)
    dataset = get_dataset(prm)
    train_set, val_set = train_val_split(dataset)
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=prm['batch_size'], shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=prm['batch_size'], shuffle=False)
    return net, train_loader, val_loader, device

def learn(net, train_data):
    net.learn(train_data)

def parameters():
    return {'lr': [0.01, 0.001, 0.0001], 'momentum': [0.9, 0.8, 0.7]}

def get_model(in_shape, out_shape, prm):
    prm = {**prm, **{'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}}
    device = get_device(prm)
    num_params = 500000
    net = Net(in_shape, out_shape, prm, device)
    for trial_prm in parameters():
        prm['lr'] = trial_prm['lr']
        prm['momentum'] = trial_prm['momentum']
        curr_params = net.count_params()
        if curr_params <= num_params:
            break
    _, _, _, _ = train_setup(net, prm)
    return net

def supported_hyperparameters():
    return {'lr', 'momentum'}
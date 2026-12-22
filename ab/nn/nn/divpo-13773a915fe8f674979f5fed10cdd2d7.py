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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_compile(net, prm, device, train_data):
    net.train_setup(prm)
    net.learn(train_data)
    return net.count_params()

def train_evaluate(net, prm, device, valid_data):
    net.to(device)
    criteria = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=prm['lr'] if 'lr' in prm else 0.01, momentum=prm['momentum'] if 'momentum' in prm else 0.9)
    net.train()

    for inputs, labels in valid_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criteria(outputs, labels)
        loss.backward()
        optimizer.step()

    return net

def train_setup(net, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    net.to(device)
    criteria = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum)
    net.train()
    return optimizer, criteria

def get_input_shape(dataset):
    # Handle the input shape according to the new specification
    if len(dataset[0][0].shape) == 3:
        return [3, 32, 32]  # channels-first C x H x W
    else:
        return [32, 32, 3]  # channels-last H x W x C

def train_setup_with_dataset(net, prm, dataset, device):
    in_shape = get_input_shape(dataset)
    net.train_setup(prm)
    train_data = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    _, _ = train_evaluate(net, prm, device, train_data)
    return net

def generate_name():
    return 'FastResNetV1_32_3'

def __print_shape__(x):
    print(x.shape)

def __export_params_helper__(module):
    return {k: v.cpu().numpy() for k, v in module.state_dict().items()}

def train_setup_with_dataset_edge(net, prm, dataset, device):
    in_shape = get_input_shape(dataset)
    net_name = generate_name()
    edge_friendly_params = {
        'lr': 0.01,
        'momentum': 0.9,
        'dropout': 0.3,
        'weight_decay': 0.0005
    }
    prm = {**prm, **edge_friendly_params}
    prm['model_name'] = net_name
    prm['model_version'] = 1
    prm['dataset_name'] = 'CIFAR10'
    prm['dataset_version'] = 1

    # Print input shape for debugging
    print(f'Training with input shape: {in_shape}')
    __print_shape__(next(iter(dataset))[0])

    # Compile the network
    train_params = train_params_edge(net, prm, device, dataset)
    train_params_count = sum(p.numel() for p in net.parameters())
    print(f'Train params count: {train_params_count}')

    # Save initial weights
    net_initial_weights = __export_params_helper__(net)

    # Train the network
    train_dataset = train_dataset_CIFAR10(dataset)
    train_data = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    net = train_setup_with_dataset(net, prm, train_dataset, device)
    net.load_state_dict(net_initial_weights)

    return net, train_params

def train_params_edge(net, prm, device, dataset):
    in_shape = get_input_shape(dataset)
    train_params = train_setup(net, prm)
    _, _ = train_evaluate(net, prm, device, dataset)
    return train_params

def train_dataset_CIFAR10(dataset):
    class TrainCIFAR10(torch.utils.data.Dataset):
        def __init__(self, dataset):
            self.dataset = dataset

        def __getitem__(self, index):
            image, label = self.dataset[index]
            return image, label

        def __len__(self):
            return len(self.dataset)

    return TrainCIFAR10(dataset)

def train_dataset_CIFAR10_edge(dataset):
    class TrainCIFAR10Edge(torch.utils.data.Dataset):
        def __init__(self, dataset):
            self.dataset = dataset

        def __getitem__(self, index):
            image, label = self.dataset[index]
            return image, label

        def __len__(self):
            return len(self.dataset)

    return TrainCIFAR10Edge(dataset)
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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout(p=prm.get('dropout', 0.2))
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=prm.get('dropout', 0.2))
        )
        self.layer2 = self._make_layer(32, 32, 2, 1)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.dropout1(x)
        x = self.layer1(x)
        x = self.layer2(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device
    return net, device

def get_input_shape(dataset):
    return (3, 32, 32) if len(dataset[0][0].shape) == 3 else (32, 32, 3)

def build_model(in_shape, out_shape, prm):
    total_params = 0
    limit_params = 500000
    in_channels = in_shape[1] if len(in_shape) == 4 else 3

    while total_params <= limit_params:
        try:
            net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
            total_params = count_params(net)
            print(f"Total params: {total_params}")
        except RuntimeError:
            break

        prm['filters'] = round((32 + total_params / limit_params * 16).clamp(min=32).max().item())
        prm['depth'] = round((2 + total_params / limit_params * 3).clamp(min=2).max().item())
        prm['dropout'] = 0.2 if total_params < limit_params * 0.85 else 0.3

    print(f"Selected params: {total_params} (max {limit_params})")
    in_shape = (in_channels, 32, 32) if in_channels != 3 else (3, 32, 32)
    return net, in_shape

def augment_and_normalize(transforms, in_shape, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    mean = [0.4914, 0.4822, 0.4465] if in_channels == 3 else [0.4914]
    std = [0.2471, 0.2435, 0.2616] if in_channels == 3 else [0.2471]
    normalize = transforms.Normalize(mean=mean, std=std)

    if prm is not None and 'crop_size' in prm:
        crop_size = prm['crop_size']
        transforms.transforms.insert(
            1,
            transforms.RandomCrop(crop_size, padding=int(crop_size * 0.1))
        )
        if 'grayscale' in prm and prm['grayscale']:
            transforms.transforms.insert(
                2,
                transforms.Grayscale()
            )

    return transforms.transforms.append(normalize)

def prepare_data(prm, train_dataset):
    in_shape = get_input_shape(train_dataset)
    prm['crop_size'] = 32 if in_shape[1] == 3 else 32 // in_shape[2]

    if prm is None:
        prm = {}

    prm['grayscale'] = False
    prm['crop_size'] = 32
    prm['brightness'] = 0.05
    prm['contrast'] = 0.05
    prm['saturation'] = 0.05
    prm['hue'] = 0.05

    if 'grayscale' not in prm:
        prm['grayscale'] = False

    transforms = torchvision.transforms.Compose(
        [
            torchvision.transforms.RandomResizedCrop(size=32),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ColorJitter(
                brightness=prm.get('brightness', 0.0) + 0.05,
                contrast=prm.get('contrast', 0.0) + 0.05,
                saturation=prm.get('saturation', 0.0) + 0.05,
                hue=prm.get('hue', 0.0) + 0.05
            ),
        ]
    )
    transforms = augment_and_normalize(transforms, in_shape, prm)

    return transforms

def create_datasets(prm, data_config):
    if 'dataset_path' in data_config:
        dataset_path = data_config['dataset_path']
    else:
        dataset_path = None

    train_dataset = torchvision.datasets.CIFAR10(
        root=dataset_path,
        train=True,
        download=True
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=dataset_path,
        train=False,
        download=True
    )

    prm['grayscale'] = False
    prm['crop_size'] = 32
    prm['brightness'] = 0.0
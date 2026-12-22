import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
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
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def get_network(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    prm_copy = prm.copy()
    prm_copy['lr'] = 0.01
    net = train_setup(net, prm_copy)[0]
    base_params = count_params(net)
    return net, base_params

def invariant_shape(dim):
    return tuple(1 for _ in range(dim))

def augment_and_resample(x):
    s = x.shape
    if len(s) == 4:
        x = torch.nn.functional.interpolate(x, size=(32, 32), mode='bilinear', align_corners=False)
    elif len(s) == 5:
        x = torch.nn.functional.interpolate(x, size=(32, 32, 1), mode='trilinear', align_corners=False)
    else:
        raise ValueError(f"Unexpected tensor shape: {s}")

    if x.shape[-1] == 1:
        x = x.repeat(1, 1, 1, 1, 1)

    transforms = torch.nn.Sequential(
        torch.nn.RandomHorizontalFlip(p=0.5),
        torch.nn.RandomVerticalFlip(p=0.5),
    )
    x = transforms(x)
    return x

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_data_transform(prm):
    def transform(image, label):
        image = augment_and_resample(image)
        image = (image - 0.5) / 0.5  # normalize to [-1, 1]
        return image, label
    return transform

def learn(model, train_data, prm):
    transform = train_data_transform(prm)
    train_data_transformed = [(transform(image, label), label) for image, label in train_data]
    model.learn(train_data_transformed)

def create_dataset(data_path, split):
    normalize = torchvision.transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])
    transform = torchvision.transforms.Compose([
        torchvision.transforms.ToTensor(),
        normalize,
    ])

    dataset = torchvision.datasets.CIFAR10(root=data_path, train=split, download=True, transform=transform)
    return dataset

def get_input_shape(dataset):
    sample = dataset[0][0]
    return invariant_shape(len(sample.shape))

def get_out_shape(dataset):
    return invariant_shape(len(dataset.classes))

def define_target_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def define_criterion():
    return nn.CrossEntropyLoss()

def get_equivalent_params(model):
    return sum(p.numel() for p in model.parameters())

def get_max_batch_size(max_mem):
    return max_mem // 4.0

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0)

def get_dropout(prm):
    return prm.get('dropout', 0.3)

def get_input_shape(dataset):
    return dataset.data.shape[1:]

def get_out_shape(dataset):
    return invariant_shape(len(dataset.classes))

def get_target_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def define_model(in_shape, out_shape, prm):
    net_params = get_max_mem() // 4 // 32 // 32 // 3 // 4
    net, base_params = get_
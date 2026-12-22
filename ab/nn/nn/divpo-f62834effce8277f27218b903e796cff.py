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
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

# Generate a unique name for the model
model_name = 'edgefriendly_v1'

def get_train_shape():
    # Use (3, 32, 32) for channels-first (C, H, W) as required
    return (3, 32, 32)

def get_model(in_shape, out_shape, prm):
    # Derive the correct input channel count from in_shape
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    device = torch.device('cpu')  # Do not include the device when initializing the model
    prm['weight_decay'] = prm.get('weight_decay', 0.0005)  # Include weight_decay if specified
    prm['dropout'] = prm.get('dropout', 0.2)  # Include dropout if specified
    model_size = sum(p.numel() for p in net.parameters())
    assert model_size <= 500000, 'Model size exceeds limit.'
    return Net(in_shape, out_shape, prm, device)

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay', 'dropout'}

def train_setup(prm):
    prm = {**{'lr': 0.01, 'momentum': 0.9}, **prm}  # Include lr and momentum
    prm['weight_decay'] = prm.get('weight_decay', 0.0005)  # Include weight_decay if specified
    prm['dropout'] = prm.get('dropout', 0.2)  # Include dropout if specified
    return prm

def get_optimizer(model, prm):
    return torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'], weight_decay=prm.get('weight_decay', 0.0))

def loss_fn():
    return nn.CrossEntropyLoss()

def data_transform(train):
    transforms = [
        nn.functional.to_pil_image,
        (transforms.RandomResizedCrop(32) if train else transforms.Resize(32)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ]
    return transforms.Compose(transforms)

def data_loader(dataset, prm):
    batch_size = prm.get('batch_size', 128)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Auto-generated dummy input for shape consistency checks (used for forward() and loss_fn())
dummy_input = torch.randn(1, 3, 32, 32, requires_grad=True)
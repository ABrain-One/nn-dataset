import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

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

def calculate_parameters(model):
    return sum(p.numel() for p in model.parameters())

def generate_unique_name():
    return 'EdgeFriendly_32x32_Conv2D'

def get_best_hyperparameters(model, train_data):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prm = {'lr': 0.01, 'momentum': 0.9}
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    criterion = nn.CrossEntropyLoss()
    model.train()

    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    return prm

def get_model(in_shape, out_shape, prm):
    name = generate_unique_name()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_size = 500000

    # Determine the input channels based on the input shape
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]

    # Design the model architecture based on the given constraints
    layers = []
    total_params = 0
    while total_params <= model_size:
        for _ in range(2):  # Add 2-3 blocks to maintain edge-friendly size
            layers.append(('conv', nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)))
            layers.append(('bn', nn.BatchNorm2d(in_channels)))
            layers.append(('relu', nn.ReLU(inplace=True)))
            total_params += sum(p.numel() for p in layers[-3:].module.parameters())

        in_channels *= 2  # Double channels for next block
        if total_params + in_channels * 16 * 8 * 8 <= model_size:  # Check if adding a block will exceed size
            layers.append(('maxpool', nn.MaxPool2d(kernel_size=2, stride=2)))
            total_params += in_channels * 16 * 8 * 8 // 4  # Estimate params for maxpool
        else:
            break  # Do not exceed the size limit

        if total_params <= model_size:
            layers.append(('avgpool', nn.AdaptiveAvgPool2d((8, 8))))
            total_params += 8 * 8 * in_channels  # Estimate params for avgpool

        if total_params <= model_size:
            layers.append(('flatten', nn.Flatten()))
            layers.append(('fc', nn.Linear(in_channels * 8 * 8, 1024)))
            layers.append(('relu', nn.ReLU(inplace=True)))
            total_params += 1024 * 1024 + 1024  # Estimate params for fc layer

            if total_params + 1024 * num_classes + 1024 <= model_size:
                layers.append(('dropout', nn.Dropout(p=prm.get('dropout', 0.2))))
                layers.append(('classifier', nn.Linear(1024, num_classes)))
                total_params += 1024 * num_classes + 1024  # Estimate params for classifier
            else:
                break  # Do not exceed the size limit

        # Check if the total params exceed the limit
        if total_params > model_size:
            break

    # Convert the list of layers into a module
    layers = [l[1] for l in layers]
    model = nn.Sequential(*layers)

    # Get the best hyperparameters for the designed model
    best_prm = get_best_hyperparameters(model, train_data)

    # Generate the final model
    Net = type(name, (nn.Module,), {
        'supported_hyperparameters': supported_hyperparameters,
        'learn': Net.train_setup,
        '__init__': lambda self, in_shape, out_shape, prm, device: None,
        'forward': lambda self, x: x,
        'train_setup': lambda self, prm: None,
        'learn': lambda self, train_data: None
    })
    net = Net(in_shape, out_shape, best_prm, device)
    net.load_state_dict(model.state_dict())

    # Check if the total parameters are within the limit
    assert calculate_parameters(net) <= model_size, "Model size exceeded."

    return net

# Auto-generated framework analysis
def analyze_framework(framework_name):
    if framework_name.lower() == 'torch':
        return {'available': True, 'version': torch.__version__}
    return {'available': False, 'version': 'N/A'}

# Synthetic dataset for evaluation
class SyntheticDataset(torch.utils.data.Dataset):
    def __init__(self, size, transform=None):
        self
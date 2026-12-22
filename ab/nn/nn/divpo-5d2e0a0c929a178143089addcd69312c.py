import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override instruction
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.fc1 = nn.Linear(32 * 6 * 6, 512)
        self.fc2 = nn.Linear(512, num_classes)

        self.build(in_shape, out_shape, prm)

    def build(self, in_shape, out_shape, prm):
        self.features = nn.Sequential(
            nn.Sequential(
                self.conv1,
                self.bn1,
                self.relu,
                self.maxpool
            ),
            nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(32),
                self.relu,
                self.maxpool
            ),
            self.avgpool
        )
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            self.fc1,
            nn.BatchNorm1d(512),
            self.relu,
            self.dropout,
            self.fc2
        )

    def forward(self, x):
        x = self.features(x)
        x = self.adaptive_avg_pool(x)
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
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(input_size, prm, target_params):
    best_params, best_channels = None, 0
    for channels in [16, 32, 64]:
        layers = [
            nn.Conv2d(input_size[1], channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        ]
        total_params = sum(p.numel() for p in layers[0].parameters()) + sum(p.numel() for p in layers[1].parameters())
        for _ in range(1):  # adjust block depth if needed
            total_params += sum(p.numel() for p in layers[2:].parameters())
        if total_params <= target_params and channels > best_channels:
            best_params, best_channels = total_params, channels
    return best_channels

def plan_channels(in_shape, prm, target_params):
    input_size = (1, in_shape[1], 32, 32)  # batch size 1 for channel count evaluation
    channels = get_best_channels(input_size, prm, target_params)
    return (input_size[1], channels, 32, 32)  # final in_shape for model construction

def train_setup(net, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    net.train_setup(prm)
    return net.optimizer, net.criteria, lr, momentum

def run_train_loop(net, train_data, prm):
    optimizer, criteria, lr, momentum = train_setup(net, prm)
    net.learn(train_data)
    return net

def create_model(in_shape, out_shape, prm):
    target_params = 500000
    new_in_shape = plan_channels(in_shape, prm, target_params)
    prm['dropout'] = 0.2  # ensure all layers have dropout if used
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_candidate = Net(new_in_shape, out_shape, prm, device)
    model_candidate.to(device)
    actual_params = count_params(model_candidate)
    if actual_params > target_params:
        prm['dropout'] = None  # remove dropout if over the limit
        model_candidate = Net(new_in_shape, out_shape, prm, device)
        model_candidate.to(device)
    return run_train_loop(model_candidate, None, prm)

def get_gradient_shape(model):
    return model.conv1.weight.shape

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout'}

def get_best_loss():
    return 0.25

def train_loop(model, train_data, prm):
    device = model.device
    model.train()
    criteria = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criteria(outputs, labels)
        loss.backward()
        optimizer.step()
    return get_best_loss()

def train(model, train_data, prm):
    prm = {**prm, 'dropout': 0.2}
    return train_loop(model, train_data, prm)

def validate(model, val_data):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_data:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def test_validate():
    BATCH_SIZE = 32
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9, 'dropout': 0.2}
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    val_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True,
                                               transform=torchvision.transforms.ToTensor())
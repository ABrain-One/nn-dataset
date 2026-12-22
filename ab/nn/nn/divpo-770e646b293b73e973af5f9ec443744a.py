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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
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
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

def get_flops(model, input_shape):
    flops = 0
    for layer in model.children():
        if isinstance(layer, nn.Conv2d):
            kernel_size = layer.kernel_size[0]
            in_channels = layer.in_channels
            out_channels = layer.out_channels
            groups = layer.groups
            padding = layer.padding[0]
            bias = layer.bias is not None
            stride = layer.stride[0]
            dilation = layer.dilation[0]
            # FLOPS: (K*K*Cin*Hout*Wout + 1)*G*Cout
            flops += (kernel_size * kernel_size * in_channels *
                       (input_shape[2] + padding * 2) *
                       (input_shape[3] + padding * 2) +
                       1) * groups * out_channels
            # FLOPS: (Cin*Hout*Wout + 1)*Cout
            flops += ((input_shape[1] + padding * 2) *
                      (input_shape[2] + padding * 2) +
                      1) * out_channels
        elif isinstance(layer, nn.Linear):
            in_features = layer.in_features
            out_features = layer.out_features
            # FLOPS: 2*Cin*Hin*Win*Hout
            flops += 2 * in_features * out_features
    return flops

def check_flops(model, input_shape):
    total_flops = get_flops(model, input_shape)
    return total_flops <= 500000

def validate_hyperparameters(prm):
    for hp_name in prm.keys():
        if hp_name not in supported_hyperparameters():
            raise ValueError(f"Invalid hyperparameter: {hp_name}")

def train(model, device, train_loader, test_loader, prm):
    validate_hyperparameters(prm)
    model.train_setup(prm)
    criterion = nn.CrossEntropyLoss()
    optimizer = model.optimizer
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    model.to(device)
    for epoch in range(1, 11):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
        scheduler.step()
        test_acc = test(model, device, test_loader)
        print(f'Epoch {epoch}: Test Acc {test_acc:.4f}')

def test(model, device, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    return correct / total

def prm_to_model_kwargs(prm):
    return {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_model_flops(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    input_shape = (1, in_shape[1], 32, 32)
    return get_flops(model, input_shape)

def make_model(in_shape, out_shape, prm):
    pruned_prm = {k: v for k, v in prm.items() if k in supported_hyperparameters()}
    model_kwargs = prm_to_model_kwargs(pruned_prm)
    flops = get_model_flops(in_shape, out_shape, pruned_prm)
    if not check_flops(Net(in_shape, out_shape, pruned_prm, device=torch.device('cpu')), (1, in_shape[1], 32, 32)):
        raise ValueError('Model too large.')
    return Net(in_shape, out_shape, pruned_prm, device=torch.device('cpu'))

def fetch_data_loader(dataset, device):
    if dataset == 'cifar10':
        transform = torchvision.transforms.Compose([
            torchvision.transforms.RandomCrop(32, padding=4),
            torchvision.transforms.RandomHorizontalFlip(),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
        test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=2)
        test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)
    return train_loader, test_loader

def train_edge_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
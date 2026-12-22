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
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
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
            self.optimizer.step()

assign_parameters = lambda : 500000  # Assign the total number of parameters of the model

def analyze_shape(in_shape):
    temp_model = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True)
    )
    out_shape = torch.rand(*in_shape).to('cpu')
    out_shape = out_shape.to(next(temp_model.parameters()).device)
    out_shape = temp_model(out_shape)
    return out_shape.shape

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    net.device = device
    return net

def get_model(in_shape, out_shape, prm):
    use_params = assign_parameters()
    net = Net(in_shape, out_shape, prm, device='cpu')
    base_params = sum(p.numel() for p in net.parameters())
    extra_params = max(0, use_params - base_params)

    try:
        prm = {
            'lr': 0.01,
            'momentum': 0.9,
            'weight_decay': 0.0005
        }
        prev_layer_output_channels = 32

        while sum(p.numel() for p in net.parameters()) <= use_params:
            out_shape = analyze_shape((3, prev_layer_output_channels, 32, 32))
            net = Net(in_shape=in_shape, out_shape=out_shape, prm=prm, device='cpu')
            prev_layer_output_channels = out_shape[0]
            net.classifier[-1] = nn.Linear(out_shape[0], num_classes)  # Replace with the correct num_classes

        train_setup(net, prm)
        torch.nn.utils.prune.structured_prune(net, 'weight', 'random_unstructured', 0.2)

    except Exception as e:
        print(f"An error occurred: {e}")
        return None

    return net

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def num_params(model):
    return sum(p.numel() for p in model.parameters())

def train_dataset(model, prm):
    device = torch.device('cpu')
    if model is not None:
        model.device = device
        model = train_setup(model, prm)
        train_dataset = torchvision.datasets.CIFAR10(root='../data', train=True, download=True,
                                                     transform=torchvision.transforms.Compose([
                                                         torchvision.transforms.RandomHorizontalFlip(),
                                                         torchvision.transforms.RandomCrop(32, padding=4),
                                                         torchvision.transforms.ToTensor(),
                                                         torchvision.transforms.Normalize((0.4914, 0.4822, 0.4465),
                                                                                            (0.2023, 0.1994, 0.2010))
                                                     ]))
        return torch.utils.data.DataLoader(train_dataset, batch_size=prm.get('batch_size', 64), shuffle=True)
    return None

def evaluate(model, val_data):
    if model is not None and val_data is not None:
        model.to(model.device)
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_data:
                images, labels = images.to(model.device), labels.to(model.device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total
    return 0.0

def objective(prm, trial, train_data):
    num_classes = 10
    in_shape = (3, 32, 32)
    out_shape = (num_classes,)

    lr = trial.suggest_float('lr', 1e-4, 6e-3)
    momentum = trial.suggest_float('momentum', 0.8, 0.999)
    weight_decay = trial.suggest_float('weight_decay', 1e-5, 5e-4)

    prm = {
        'lr': lr,
        'momentum': momentum,
        'weight_decay': weight_decay,
        'batch_size': 64
    }

    model = get_model(in_shape, out_shape, prm)
    if model is not None:
        try:
            val_data = train_dataset(model, prm)
            accuracy = evaluate(model, val_data)
            return accuracy
        except Exception as e:
            print(f"An error occurred during evaluation: {e}")
            return 0.0
    return 0.0
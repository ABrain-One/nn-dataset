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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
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
    net.to(device)
    return net, device

def get_learn_criteria(net):
    return net.criteria[0], net.optimizer

def get_input_shape(dataset):
    # Use this to generate a valid shape for the model
    # For CIFAR-10, the result should be (3, 32, 32) for channels-first (C, H, W)
    return (3, 32, 32) if len(dataset) else (3,)

def generate_model(in_shape, out_shape, prm):
    total_params = 0
    while total_params <= 500000:
        net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
        total_params = count_params(net)
        if total_params > 500000:
            continue
        input_size = (1, in_shape[1], 32, 32) if len(in_shape) == 4 else (1, 3, 32, 32)
        dummy_input = torch.randn(input_size)
        try:
            torch.jit.script(net).save("temp.pth")
            torch.jit.script(net)(dummy_input)
        except Exception as e:
            print(f"Failed with params {total_params} due to {e}")
            continue
        print(f"Succeeded with params {total_params}")
        return net
    print("Failed to find a model within the parameter limit.")
    return None

def run_edge_training(dataset, prm):
    if not dataset:
        return None
    in_shape = get_input_shape(dataset)
    out_shape = (len(dataset.classes),)
    net = generate_model(in_shape, out_shape, prm)
    if net is not None:
        net, device = train_setup(net, prm)
        learn_criteria, _ = get_learn_criteria(net)
        return EdgeTrainer(net, learn_criteria, device)
    return None

class EdgeTrainer:
    def __init__(self, model, criterion, device):
        self.model = model.to(device)
        self.criterion = criterion
        self.device = device

    def train_loop(self, train_loader):
        self.model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.model.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.model.step()
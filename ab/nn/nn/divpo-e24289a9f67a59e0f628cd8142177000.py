import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels for CIFAR-10
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_train_setup(net, prm):
    device = torch.device('cuda')
    x = torch.randn(1, *net.input_shape[1:], requires_grad=True)
    net.train_setup(prm)
    out = net(x)
    assert out.sum().backward()
    return not torch.any(x.grad == 0)

def get_best_hyperparams(net, train_data):
    prm = {'lr': 0.01, 'momentum': 0.9}
    net.learn_rate = 0.01
    net.momentum = 0.9
    net.optimizer = None
    net.criteria = None
    net.optimizer = torch.optim.SGD(net.parameters(), lr=net.learn_rate, momentum=net.momentum)
    net.criteria = nn.CrossEntropyLoss()
    return prm

def get_model_complexity_info(net, input_size):
    input_tensor = torch.zeros((1, *input_size))
    macs, params = torch.profile(net, inputs=(input_tensor,), verbose=False)
    return {'macs': macs.item(), 'params': params.item()}

def prune_model(net):
    # No pruning for this basic implementation
    return net

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.to(device)
    net.criteria = nn.CrossEntropyLoss().to(device)
    net.optimizer = torch.optim.SGD(
        net.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9)
    )

def train_loop(net, train_data):
    net.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(net.device), labels.to(net.device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3)
        net.optimizer.step()

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Net(in_shape, out_shape, prm, device)
    net.input_shape = in_shape
    net.output_shape = out_shape
    net.device = device
    net.learn_rate = prm.get('lr', 0.01)
    net.momentum = prm.get('momentum', 0.9)
    net.criteria = nn.CrossEntropyLoss().to(device)
    net.optimizer = torch.optim.SGD(
        net.parameters(),
        lr=net.learn_rate,
        momentum=net.momentum
    )
    return net

def get_best_hyperparameters(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, torch.device('cpu'))
    return get_best_hyperparams(net, prm)

def design_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **{k: v for k, v in prm.items() if k in supported_hyperparameters()}
    }
    net = get_model(in_shape, out_shape, prm)
    train_setup(net, prm)
    return net

def design_model_edge(in_shape, out_shape, prm):
    net = design_model(in_shape, out_shape, prm)
    params_total = net.count_params()
    while params_total > 500000:
        net = prune_model(net)
        params_total = net.count_params()
    return net

def train_model(net, train_data):
    train_setup(net, {'lr': 0.01, 'momentum': 0.9})
    train_loop(net, train_data)
    return net

def evaluate_model(net, test_data):
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_data:
            inputs, labels = inputs.to(net.device), labels.to(net.device)
            outputs = net(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return correct / total

def get_complexity_info(net, input_size):
    return get_model_complexity_info(net, input_size)

def optimize_hyperparameters(net, train_data, input_size, prm):
    best_acc = 0.0
    best_prm = None
    prm_combinations = {
        'lr': [0.01, 0.001],
        'momentum': [0.9, 0.8],
        'dropout': [0.2, 0.3]
    }
    for lr in prm_combinations['lr']:
        for momentum in prm_combinations['momentum']:
            for dropout in prm_combinations['dropout']:
                if dropout in prm and prm[dropout] != dropout:
                    continue
                new_prm = prm.copy()
                new_prm['lr'] = lr
                new_prm['momentum'] = momentum
                if dropout not in prm:
                    new_prm
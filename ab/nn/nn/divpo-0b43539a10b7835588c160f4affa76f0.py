import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # 3 for CIFAR-10
        num_classes = out_shape[0]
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
        return self.classifier(x)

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device

def get_model(in_shape, out_shape, prm):
    return Net(in_shape, out_shape, prm, device=None)

def check_shape(in_shape):
    # Generate a dummy forward pass output to get an expected shape (no backward pass needed)
    x = torch.randn(*in_shape)
    for _ in range(2):  # Apply several layers to make the shape larger
        for _ in range(2):  # Apply 2 blocks with stride 1 to make the shape larger
            x = torch.nn.functional.relu(
                torch.nn.functional.max_pool2d(
                    torch.nn.functional.conv2d(x, torch.nn.Parameter(torch.randn(32, 32, 3, 3)), stride=1, padding=1),
                    2, 2
                )
            )
        x = torch.nn.functional.relu(
            torch.nn.functional.adaptive_avg_pool2d(
                torch.nn.functional.conv2d(x, torch.nn.Parameter(torch.randn(32, 32, 3, 3)), stride=1, padding=1),
                (6, 6)
            )
        )
    return x.shape

def get_best_channels(in_shape, out_shape, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    best_channels = None
    best_error = float('inf')
    for channels in [16, 32, 64, 128]:
        net = Net((in_channels, 32, 32), out_shape, prm, device=None)
        try:
            with torch.no_grad():
                x = torch.randn(*in_shape)
                y = net(x)
                error = (y.sum() - out_shape[0] * 1.0) ** 2
            if error < best_error:
                best_error = error
                best_channels = channels
        except RuntimeError:
            continue
    return best_channels

def get_params_for_shape(in_shape, out_shape, prm):
    channels = get_best_channels(in_shape, out_shape, prm)
    in_shape_for_net = (channels, 32, 32) if len(in_shape) == 4 else (channels, 32, 32, 32)
    net = Net(in_shape_for_net, out_shape, prm, device=None)
    total_params = sum(p.numel() for p in net.parameters())
    return total_params

def final_model(in_shape, out_shape, prm):
    prm = prm.copy()
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    best_error = float('inf')
    best_prm = None
    max_channels = get_best_channels(in_shape, out_shape, prm)

    for channels in [16, 32, 64, 128]:
        if channels > max_channels:
            continue
        net_params = {
            'in_channels': channels,
            'out_channels': channels,
            'num_blocks': 2,
            'num_classes': out_shape[0]
        }
        net = Net(in_shape, out_shape, prm, device=None)
        total_params = sum(p.numel() for p in net.parameters())
        if total_params > 500000:
            continue
        try:
            train_setup(net, prm)
            x = torch.randn(*in_shape)
            y = net(x)
            error = (y.sum() - out_shape[0] * 1.0) ** 2
            if error < best_error:
                best_error = error
                best_prm = prm.copy()
        except RuntimeError:
            continue

    if best_prm is None:
        raise RuntimeError("Failed to create a model that fits within the parameter limit.")

    return get_model(in_shape, out_shape, best_prm)

# Entry point to generate the final model
def learn(in_shape, out_shape, prm):
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    return final_model(in_shape, out_shape, prm)
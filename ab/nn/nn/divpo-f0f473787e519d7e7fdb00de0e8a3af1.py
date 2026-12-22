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
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(dataset):
    # This is the only part where we handle in_shape differently:
    in_shape = dataset[0][0].shape
    return (in_shape[1], in_shape[2], in_shape[3])  # channels-first: (C, H, W)

def learn(net, train_data):
    net.learn(train_data)

def count_params(net):
    return net.count_params()

def closest_shape(shape, layer_limit):
    # Must be divisible by 8 (low-level requirement for channels_first)
    # Must fit into layer_limit (params limit)
    # Must be channels-first (C, H, W)
    channels = [int(shape[0] / 8) * 8, int(shape[0] / 4) * 4, int(shape[0] / 2) * 2, shape[0]]
    channels = [c for c in channels if c % 8 == 0]
    channels.sort()
    for c in reversed(channels):
        total_params = ((c * shape[1] * shape[2] + c * 2) * shape[3] + c) * 3
        if total_params <= layer_limit * 1000000:
            return (c, shape[1], shape[2])  # channels-first: (C, H, W)
    return shape

def design_model(in_shape, out_shape, prm):
    layer_limit = prm.get('units', 0)  # from analysis, this is the constraint we can apply to params
    in_shape = closest_shape(in_shape, layer_limit)  # ensure channels are divisible by 8, fit into layer_limit
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    learn(model, None)  # warm-up
    count = count_params(model)
    assert count <= layer_limit * 1000000, f"Total params {count} exceed limit {layer_limit * 1000000}"
    return model

def analyze_dataset(dataset):
    in_shape = get_input_shape(dataset)
    out_shape = dataset.dataset.classes  # classes is a list of class names
    return in_shape, out_shape

def run_analysis(dataset_cls):
    dataset = dataset_cls(root='.', train=True, download=True)
    in_shape, out_shape = analyze_dataset(dataset)
    prm = {'lr': 0.01, 'momentum': 0.9}  # common defaults
    return design_model(in_shape, out_shape, prm)

def get_unique_name():
    return "TinyConvEfficient"

def get_model(dataset_cls):
    return run_analysis(dataset_cls)

def get_best_learning_rate(model, train_data):
    prm = {'momentum': 0.9}  # fixed, no need for early exit
    device = next(model.parameters()).device
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=prm['momentum'])
    best_loss = float('inf')
    best_lr = 0.01
    patience = 0
    max_patience = 3
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        current_lr = optimizer.param_groups[0]['lr']
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_lr = current_lr
            patience = 0
        else:
            patience += 1
            if patience >= max_patience:
                return best_lr
    return best_lr

def train_model(model, train_data, prm):
    best_lr = get_best_learning_rate(model, train_data)
    prm['lr'] = best_lr
    train_setup(model, prm)
    model.learn(train_data)
    return model
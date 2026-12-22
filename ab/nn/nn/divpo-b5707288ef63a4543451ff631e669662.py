import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        self.num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()


def check_training_setup(net, prm, device, dummy_input):
    # Check input size and device
    assert isinstance(dummy_input, torch.Tensor) and dummy_input.dim() == 4, 'Input must be BCHW'
    assert dummy_input.device.type == 'cpu', 'Input must be on CPU'
    assert dummy_input.device.index is None, 'Input must be on CPU'
    # Generate dummy labels (not necessary, but should work without RuntimeError)
    labels = torch.zeros(dummy_input.size(0), dtype=torch.long, device=device)
    # Create a dummy dataset and test learning process
    train_data = [(dummy_input, labels)]
    net.train_setup(prm)
    net.to(device)
    net.learn(train_data)
    net.to('cpu')

def prune_module(module):
    if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
        module.track_running_stats = False
        module.num_batches_tracked = 0
    return module

def prune_modules_inplace(model):
    if isinstance(model, nn.Sequential):
        for child_name, child_module in model.named_children():
            if isinstance(child_module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                child_module.track_running_stats = False
                child_module.num_batches_tracked = 0
    elif isinstance(model, (nn.Conv2d, nn.Linear)):
        model.bias.requires_grad = False
        prune_module(model.weight)
    elif isinstance(model, nn.ModuleList) or isinstance(model, nn.ModuleDict):
        for child_module in model:
            prune_modules_inplace(child_module)

def prune_conv_and_linear(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        return prune_module(m)
    return m

def get_model_size(model):
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    return param_size + buffer_size

def prune_model_to_size(model, size_limit):
    model = prune_modules_inplace(model)
    model.apply(prune_conv_and_linear)
    model_size = get_model_size(model)
    if model_size <= size_limit:
        return model
    else:
        raise RuntimeError(f"Model size ({model_size}) exceeds the limit ({size_limit})")

def create_model(in_shape, out_shape, prm):
    pruned_size = 500000
    device = torch.device('cpu')
    dummy_input = torch.rand(1, *in_shape)
    net = Net(in_shape, out_shape, prm, device)
    check_training_setup(net, prm, device, dummy_input)
    try:
        net = prune_model_to_size(net, pruned_size)
    except RuntimeError:
        return None
    return net

def get_best_hyperparameters(trial):
    # Optimize learning rate and momentum only
    return {
        'lr': trial.suggest_categorical('lr', [0.001, 0.005, 0.01, 0.05]),
        'momentum': trial.suggest_categorical('momentum', [0.8, 0.9, 0.95]),
    }

def train_setup(net, prm):
    net.train()
    net.criteria = (nn.CrossEntropyLoss().to(net.device),)
    net.optimizer = torch.optim.SGD(
        net.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9)
    )

def learn(net, train_data):
    for inputs, labels in train_data:
        inputs, labels = inputs.to(net.device), labels.to(net.device)
        net.optimizer.zero_grad()
        outputs = net(inputs)
        loss = net.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
        net.optimizer.step()

def train_loop(net, prm, train_data):
    train_setup(net, prm)
    for epoch in range(1, prm.get('epochs', 1) + 1):
        learn(net, train_data)
    return net

def train_model(in_shape, out_shape, prm):
    net = create_model(in_shape, out_shape, prm)
    if net is None:
        return None
    pruned_size = 500000
    if get_model_size(net) > pruned_size:
        return None
    best_hyperparameters = get_best_hyperparameters(prm)
    return train_loop(net, best_hyperparameters, None)

def supported_hyperparameters():
    return {'lr', 'momentum'}
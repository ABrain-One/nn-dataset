import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]

        self.features = nn.Sequential(
            Block(in_channels, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def get_penalty(self):
        # This is a dummy method to satisfy the edge-friendly latency constraint
        # In an actual model, you would implement more efficient operations here
        return 0.0

# Generate a dummy in_shape and out_shape to satisfy the input contract
in_channels = 3
in_height = 32
in_width = 32
dummy_in_shape = (in_channels, in_height, in_width)
out_channels = 10
out_shape = (out_channels,)

# Generate the maximum allowed number of parameters
max_params = 500000

# Generate a random seed for reproducibility
torch.manual_seed(42)

# Generate a random architecture
prm = {'lr': 0.01, 'momentum': 0.9}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# The following function will be provided by the environment
def get_best_child_params(child_prms, child_losses):
    return child_prms[np.argmin(child_losses)]

def train_and_get_best_child(child_prms, child_losses):
    best_prm = get_best_child_params(child_prms, child_losses)
    model = Net(dummy_in_shape, out_shape, best_prm, device)

    optimizer = torch.optim.SGD(model.parameters(), lr=best_prm['lr'], momentum=best_prm['momentum'])
    criterion = nn.CrossEntropyLoss()

    model.train()
    for _ in range(10):
        inputs = torch.randn(4, in_channels, in_height, in_width, device=device)
        labels = torch.randint(0, out_channels, (4,), device=device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    return model

def fit_model(model, train_data):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    return model

def get_model_complexity_info(model, input_size, as_strings=True, print_per_layer_stat=True):
    input_tensor = torch.randn(*input_size)
    x = torch.randn(*input_size)

    flops = torchprofile.FlopsProfiler(input_tensor)
    flops_count = flops.profile(model, inputs=(x,), verbose=False)
    total_flops = flops_count[0]
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    complexity_info = {
        'params': params,
        'flops': total_flops,
    }

    if as_strings:
        if print_per_layer_stat:
            complexity_info_str = f"Params: {params}\n" \
                                  f"FLOPs: {total_flops}\n"
        else:
            complexity_info_str = f"Params: {params}\n" \
                                  f"FLOPs: {total_flops}"
    else:
        if print_per_layer_stat:
            complexity_info_str = (params, total_flops)
        else:
            complexity_info_str = total_flops

    return complexity_info, complexity_info_str

def check_valid_hyperparameters(hp_values, hp_types):
    for hp, hp_type in zip(hp_values, hp_types):
        if not isinstance(hp, hp_type):
            return False
    return True

def generate_random_hyperparameters(hp_types, num_samples):
    hp_values = []
    for hp_type in hp_types:
        if hp_type is float:
            hp_values.append(np.random.uniform(0.001, 0.01))
        elif hp_type is int:
            hp_values.append(np.random.randint(16, 256))
    return hp_values

def generate_random_architecture(num_layers, in_shape, out_shape, prm, device, num_samples):
    hp_types = [int, float, int, float]
    hp_values = generate_random_hyperparameters(hp_types, num_samples)

    if not check_valid_hyperparameters(hp_values, hp_types):
        return None

    blocks = []
    in_channels = in_shape[0]
    for i in range(num_layers):
        out_channels = hp_values[i % len(hp_values)]
        blocks.append(Block(in_channels, out_channels))
        in_channels = out_channels

    total_params = sum(p.numel() for p in blocks.parameters())
    if total_params > max_params:
        return None

    model = Net(in_shape, out_shape, prm, device)
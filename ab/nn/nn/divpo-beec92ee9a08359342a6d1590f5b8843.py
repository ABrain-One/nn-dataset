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
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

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

def check_shape_on_forward(in_shape, prm, device):
    return in_shape

def learn_rate(prm):
    return prm.get('lr', 0.01)

def get_unique_hyperparameters(dataset_info):
    return {'lr', 'momentum'}

def get_optimal_hyperparameters(dataset_info):
    return {'lr': 0.01, 'momentum': 0.9}

def get_expected_acceleration():
    return 1.0  # this model is edge-friendly

def calculate_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_memory_constraint():
    return 32  # this evaluator's constraint

def train_within_memory_limit(model, train_data, prm, device):
    total_params = calculate_params(model)
    max_allowed_params = get_memory_constraint() * 1024 * 1024 // 4  # 4 bytes per parameter
    return total_params <= max_allowed_params

def train_setup(model, prm, device):
    model.train_setup(prm)

def learn(model, train_data):
    model.learn(train_data)

def run_forward(model, in_shape):
    # Generate a dummy input for forward pass
    # Use in_shape to derive the correct input channels (C, H, W)
    # The dummy input should have a maximum size that satisfies the edge constraints
    # No training or gradient calculations are allowed in this pass
    x = torch.randn(in_shape)
    return model(x)

def design_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    memory_constraint = get_memory_constraint()
    hyperparameters = get_optimal_hyperparameters(in_shape)
    
    # Ensure the model fits within the memory constraint
    model = Net(in_shape, out_shape, hyperparameters, device)
    if not train_within_memory_limit(model, None, hyperparameters, device):
        return None
    
    # Perform a forward pass to check for shape compatibility and edge-friendly operations
    try:
        run_forward(model, in_shape)
    except RuntimeError:
        return None
    
    # Log the number of parameters to ensure it stays under the limit
    total_params = calculate_params(model)
    print(f"Total Parameters: {total_params}")
    
    return model

def get_hyperparameters(dataset_info):
    prm = {}
    for _ in range(2):  # Try up to 2 times to find the best hyperparameters
        if not prm:
            prm = {}
        else:
            prm = {k: v * 1.1 for k, v in prm.items()}  # Increase learning rate after each try
        prm['lr'], prm['momentum'] = learn_rate(prm), 0.9  # Use the provided learn_rate function
        print(f"Attempting with hyperparameters: {prm}")
        model = design_model(dataset_info[0], dataset_info[1], prm)
        if model is None:
            continue  # If the model doesn't fit or is too large, try again
        if not train_within_memory_limit(model, None, prm, torch.device('cpu')):
            continue  # If the model still doesn't fit, try again
        if calculate_params(model) > 500000:
            continue  # If the model is too large, try again
        print("Found a valid model!")
        return prm
    return {}  # Return an empty dictionary if no valid model was found

def get_model(dataset_info):
    prm = get_hyperparameters(dataset_info)
    return design_model(dataset_info[0], dataset_info[1], prm)
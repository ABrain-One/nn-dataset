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
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm):
    model.train_setup(prm)

def get_model(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return model.to(torch.device('cpu')), model.count_params()

def get_input_size():
    return (3, 32, 32)  # channels-first (C, H, W)

def estimate_latency():
    # This is a placeholder for latency estimation. In a real scenario, you'd run profiling on a dummy input.
    return 0.3  # seconds

def validate(model, val_loader, prm):
    model.to(device)
    criteria = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
    model.train()
    for inputs, labels in val_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criteria(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        optimizer.step()
    return model

# Generate a unique name for the model based on the hyperparameters
def generate_model_name(prm):
    name_parts = ['cifar10_model']
    if 'lr' in prm:
        name_parts.append(f'lr_{prm["lr"]}')
    if 'momentum' in prm:
        name_parts.append(f'mom_{prm["momentum"]}')
    return '_'.join(name_parts)

# Dummy function for edge-friendly serialization
def serialize_for_edge(model):
    # This is a placeholder for actual serialization logic.
    # In a real implementation, you would convert the model to a format suitable for deployment on edge devices.
    return model.state_dict()

# Dummy function for edge-friendly inference
def infer_on_edge(serialized_model, input_data):
    # This is a placeholder for actual inference logic.
    # In a real implementation, you would load the model state and run inference on edge devices.
    device = torch.device('cpu')  # Placeholder for edge device selection
    model = Net(get_input_size(), (10,), {'lr': 0.01, 'momentum': 0.9}, device)
    model.load_state_dict(serialized_model)
    model.to(device)
    model.eval()
    with torch.no_grad():
        output = model(input_data)
    return output

# Entry point for model training
def train_model(in_shape, out_shape, prm):
    model, params = get_model(in_shape, out_shape, prm)
    print(f"Training model with {params} parameters.")
    return model

# Entry point for model generation (for scenario with no prior training data)
def generate_model(in_shape, out_shape, prm):
    model_name = generate_model_name(prm)
    print(f"Generating new model '{model_name}'.")
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return model, model_name

# Entry point for edge-friendly model serialization
def edge_friendly_serialize(model):
    print("Performing edge-friendly model serialization.")
    serialized_model = serialize_for_edge(model)
    return serialized_model

# Entry point for edge-friendly model inference
def edge_friendly_infer(serialized_model, input_data):
    print("Performing edge-friendly model inference.")
    output = infer_on_edge(serialized_model, input_data)
    return output

# Placeholder for the device object
device = torch.device('cpu')
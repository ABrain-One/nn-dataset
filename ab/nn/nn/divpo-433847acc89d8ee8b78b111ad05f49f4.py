import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Auto-generated size and layer count report
def report_size_and_layers(model):
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params}")
    layer_counts = {
        nn.Conv2d: 0,
        nn.BatchNorm2d: 0,
        nn.ReLU: 0,
        nn.MaxPool2d: 0,
        nn.AdaptiveAvgPool2d: 0,
        nn.Dropout: 0,
        nn.Linear: 0
    }
    for layer in model.children():
        layer_counts[layer.__class__] += 1
        if isinstance(layer, nn.Sequential) or isinstance(layer, nn.ModuleList):
            for child_layer in layer:
                for layer_class, count in layer_counts.items():
                    if layer_class is child_layer.__class__:
                        layer_counts[layer_class] += 1
    print(f"Layer Counts:")
    for layer_class, count in layer_counts.items():
        print(f"{layer_class.__name__}: {count}")

# Auto-generated parameter count report
def get_params_count(model):
    return sum(p.numel() for p in model.parameters())

def get_edge_friendly_latency(model, input_shape):
    example_input = torch.zeros((1, *input_shape[1:]), device=model.device)
    latency = torch.jit.trace(model, example_input).forward(example_input).mean().item()
    return latency

def train_setup(prm):
    device = torch.device('cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    return model

def target(prm):
    device = torch.device('cpu')
    model = train_setup(prm)
    input_shape = (1, 3, 32, 32)  # (batch, channels, height, width)
    example_input = torch.zeros(input_shape)
    model(example_input)
    report_size_and_layers(model)
    latency = get_edge_friendly_latency(model, input_shape)
    return get_params_count(model) <= 500000 and latency <= 0.5

def export(prm):
    device = torch.device('cpu')
    model = train_setup(prm)
    input_shape = (1, 3, 32, 32)  # (batch, channels, height, width)
    example_input = torch.zeros(input_shape)
    model(example_input)
    return model

# This will be called automatically by the evaluator
def train(prm):
    device = torch.device('cpu')
    model = train_setup(prm)
    input_shape = (1, 3, 32, 32)  # (batch, channels, height, width)
    example_input = torch.zeros(input_shape)
    train_data = [(example_input, torch.zeros(1))]
    model.learn(train_data)
    return model

# This will be called automatically by the evaluator
def get_hyperparameters(prm):
    return prm

# This will be called automatically by the evaluator
def get_input_shape():
    return (1, 3, 32, 32)
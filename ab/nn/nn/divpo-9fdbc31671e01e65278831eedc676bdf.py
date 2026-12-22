import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derived from input shape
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_learning_rate(net):
    return next(iter(net.optimizer.state.values())).lr

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def build_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        **prm
    }
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    prm['learning_rate'] = prm['lr']
    return train_setup(model, prm)[0], count_params(model), get_learning_rate(model)

def analyze_model(m):
    import torch.nn as nn
    layers = []
    for _, mod in m.named_children():
        if len(list(mod.children())) == 0:
            layers.append(mod)
        else:
            layers.extend(analyze_model(mod))
    return layers

def get_unique_hyperparameters():
    base_hyperparameters = {'lr', 'momentum', 'weight_decay'}
    model_hyperparameters = supported_hyperparameters()
    return model_hyperparameters - base_hyperparameters

def get_edge_latency():
    # Dummy dataset to estimate edge latency
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}
    dummy_input = torch.randn(*in_shape)
    
    model, _, _ = build_model(in_shape, out_shape, prm)
    layers = analyze_model(model)
    
    latency = 0.0
    for layer in layers:
        if isinstance(layer, nn.Conv2d):
            layer_input_size = layer.in_features
            layer_output_size = layer.out_features
            layer_params = layer.weight.numel()
            layer_latency = layer_input_size * layer_output_size * layer_params
            latency += layer_latency
        else:
            layer_params = sum(p.numel() for p in layer.parameters() if p.requires_grad)
            latency += layer_params
    
    edge_latency = latency / 1000.0  # Convert to milliseconds
    return edge_latency

def get_hyperparameter_combinations():
    base_combinations = [
        {'lr': 0.01, 'momentum': 0.9},
        {'lr': 0.001, 'momentum': 0.99},
        {'lr': 0.0001, 'momentum': 0.999},
    ]
    unique_hyperparameters = get_unique_hyperparameters()
    
    if 'weight_decay' in unique_hyperparameters:
        base_combinations = [
            {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005},
            {'lr': 0.001, 'momentum': 0.99, 'weight_decay': 0.0005},
            {'lr': 0.0001, 'momentum': 0.999, 'weight_decay': 0.0005},
        ]
    
    return base_combinations

def get_best_hyperparameters(train_data):
    base_combinations = get_hyperparameter_combinations()
    best_hyperparameters = None
    best_edge_latency = float('inf')
    
    for prm in base_combinations:
        model, params_count = build_model((3, 32, 32), (10,), prm)
        if params_count <= 500000:
            edge_latency = get_edge_latency()
            if edge_latency < best_edge_latency:
                best_edge_latency = edge_latency
                best_hyperparameters = prm
    
    return best_hyperparameters

def evaluate_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def train_model(model, train_loader, test_loader, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    
    for epoch in range(10):
        model.learn(train_loader)
        accuracy = evaluate_model(model, test_loader)
        print(f'Epoch [{epoch+1}/10], Accuracy: {accuracy:.4f}')

def main():
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9}
    
    best_hyperparameters = get_best_
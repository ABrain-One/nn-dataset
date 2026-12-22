import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.fc1 = nn.Linear(128 * 6 * 6, 1024)
        self.fc2 = nn.Linear(1024, num_classes)

        self.to(device)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.conv3(x)
        x = self.relu(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def train_setup(self, prm):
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

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def prm_validate(prm):
    for k in prm:
        if k not in supported_hyperparameters():
            return False
    return True

def get_best_hyperparameters(trial_results):
    best_result = None
    best_prm = None
    for trial_prm, result in trial_results:
        if not prm_validate(trial_prm):
            continue
        if best_result is None or result['accuracy'] > best_result['accuracy']:
            best_result = result
            best_prm = trial_prm
    return best_prm

def get_best_hyperparameters_with_limit(trial_results, max_params):
    best_result = None
    best_prm = None
    for trial_prm, result in trial_results:
        if not prm_validate(trial_prm):
            continue
        if result['params'] > max_params:
            continue
        if best_result is None or result['accuracy'] > best_result['accuracy']:
            best_result = result
            best_prm = trial_prm
    return best_prm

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

def count_parameters(self):
    return sum(p.numel() for p in self.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def check_point(train_data, prm, device):
    in_shape = train_data[0][0].shape
    num_classes = len(train_data[0][1])
    net = Net(in_shape, (num_classes,), prm, device)
    best_prm = get_best_hyperparameters([(prm, {'accuracy': 0.5, 'params': net.count_parameters()})])
    return best_prm

def analyze_data(train_data):
    pass  # Implement if needed

def design_model(in_shape, out_shape, prm, device):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    num_classes = out_shape[0]

    # Target parameters budget
    target_params = 500000

    # Your design logic here
    class SimpleCNN(nn.Module):
        def __init__(self, in_channels, num_classes, prm, device):
            super(SimpleCNN, self).__init__()
            self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
            self.relu = nn.ReLU(inplace=True)
            self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
            self.fc1 = nn.Linear(32 * 16 * 16, num_classes)

        def forward(self, x):
            x = self.conv1(x)
            x = self.relu(x)
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.fc1(x)
            return x

    # Instantiate a dummy model to estimate parameters
    dummy_model = SimpleCNN(in_channels, num_classes, prm, device)
    params = sum(p.numel() for p in dummy_model.parameters() if p.requires_grad)

    # Adjust layers based on parameters
    while params > target_params:
        for layer in dummy_model.children():
            for param in layer.parameters():
                param.requires_grad = False
            if isinstance(layer, nn.Conv2d):
                layer.out_channels //= 2
                layer.kernel_size = (layer.kernel_size[0] + 1) // 2, (layer.kernel_size[1] + 1) // 2
                layer.in_channels = layer.groups
            elif isinstance(layer, nn.Linear):
                layer.out_features //= 2
                layer.in_features = layer.in_features // 2 + 1
            params = sum(p.numel() for p in dummy_model.parameters() if p.requires_grad)
            break

    # Use the pruned layers to create the final model
    final_model = SimpleCNN(in_channels, num_classes, prm, device)

    # Copy weights from dummy_model to final_model
    for final_layer, dummy_layer in zip(final_model.children(), dummy_model.children()):
        final_layer.weight.data = dummy_layer.weight.data
        final_layer.bias.data = dummy_layer.bias.data

    return final_model

# This design
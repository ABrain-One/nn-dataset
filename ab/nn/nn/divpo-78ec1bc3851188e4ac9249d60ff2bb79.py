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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2)
        self.layer2 = self.make_layer(32, 64, 2, stride=2)
        self.layer3 = self.make_layer(64, 128, 2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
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
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=0.0005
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

# Auto-generated size constraint to meet params <= 500000:
params_count = lambda m: sum(p.numel() for p in m.parameters() if p.requires_grad)
Net.get_regressor_size = lambda: 1  # Set to 1 since we're designing a classifier
target_params = 500000
def design_constraint(prm, in_shape, out_shape, device):
    net = Net(in_shape, out_shape, prm, device)
    current_params = params_count(net)
    if current_params > target_params:
        return False  # Over the limit, must simplify
    return current_params

def experimental_design(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prm_copy = prm.copy()
    prm_copy['lr'] = 0.01  # Standard starting value
    budget_factor = 1.0  # Can be adjusted for edge-optimality
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    best_accuracy = 0.0
    best_config = {}

    # Candidates to consider:
    # 3x3_conv, 5x5_conv, same_3x3, depthwise_conv, reduce_units
    # (others can be added if resource analysis indicates they're within budget)
    candidates = {
        '3x3_conv': lambda: 32,
        '5x5_conv': lambda: 32,
        'same_3x3': lambda: 32,
        'depthwise_conv': lambda: 32,
        'reduce_units': lambda: 32,
    }

    for name, size_fn in candidates.items():
        size_upper_bound = size_fn()
        size_lower_bound = int(size_upper_bound * 0.6)  # Empirically found limit
        for units_ratio in [0.5, 0.75, 1.0, 1.25, 1.5]:
            units = int(size_lower_bound + (size_upper_bound - size_lower_bound) * units_ratio)
            if units < size_upper_bound:
                new_config = prm_copy.copy()
                new_config['units'] = units
                net_size = design_constraint(new_config, in_shape, out_shape, device)
                if net_size is not None:
                    accuracy = net_size * budget_factor
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_config = new_config

    return best_config

def train_setup(net, prm):
    net.train_setup(prm)
    return net

def learn(net, train_data):
    net.learn(train_data)
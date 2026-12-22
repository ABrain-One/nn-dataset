import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()


def check_shape(prm):
    return [1, 3, 32, 32]

def get_dropout_rate(prm):
    return prm.get('dropout', 0.2)

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0005)

def analyze_dataset(dataset):
    return len(dataset) > 1000

def calculate_parameters(model):
    return sum(p.numel() for p in model.parameters())

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(check_shape(prm), [10], prm, device)
    model.train_setup(prm)
    return model

def validate_dataset(dataset, prm):
    model = train_setup(prm)
    optimizer = torch.optim.SGD(model.parameters(), lr=get_learning_rate(prm), momentum=get_momentum(prm), weight_decay=get_weight_decay(prm))
    loss_fn = nn.CrossEntropyLoss()
    model.to(device)
    return analyze_dataset(dataset)

def design_model(in_shape, out_shape, prm):
    assert validate_dataset(None, prm)
    prm['dropout'] = get_dropout_rate(prm)
    total_params = 500000
    edge_friendly = True
    target_latency = 0.01
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = None
    try_layers = [
        nn.Conv2d,
        nn.BatchNorm2d,
        nn.ReLU,
        nn.MaxPool2d,
        nn.AdaptiveAvgPool2d,
        nn.Linear
    ]
    try_hyperparameters = {'lr': [0.01, 0.001], 'momentum': [0.9, 0.85], 'weight_decay': [0.0005, None]}
    best_loss = float('inf')

    for layer in try_layers:
        layer_name = layer.__name__.lower()
        if layer_name in ['maxpool2d', 'adaptiveavgpool2d']:
            for pool_size in [[2, 2], [3, 3]]:
                layer_params = {layer_name: pool_size}
                new_model = Net(in_shape, out_shape, prm, device)
                new_params = calculate_parameters(new_model)
                if new_params <= total_params:
                    model = new_model
                    best_loss = None
        elif layer_name == 'conv2d':
            for channels in [16, 32, 64, 128]:
                layer_params = {layer_name: (3, channels, 1, 1)}
                new_model = Net(in_shape, out_shape, prm, device)
                new_params = calculate_parameters(new_model)
                if new_params <= total_params:
                    model = new_model
                    best_loss = None
        elif layer_name == 'linear':
            for hidden_size in [64, 128, 256]:
                layer_params = {layer_name: hidden_size}
                new_model = Net(in_shape, out_shape, prm, device)
                new_params = calculate_parameters(new_model)
                if new_params <= total_params:
                    model = new_model
                    best_loss = None
        else:
            layer_params = {layer_name: None}
            new_model = Net(in_shape, out_shape, prm, device)
            new_params = calculate_parameters(new_model)
            if new_params <= total_params:
                model = new_model
                best_loss = None

        if model:
            if edge_friendly:
                try_latency = [0.001, 0.002, 0.005] if target_latency > 0.005 else [0.001, 0.002]
            else:
                try_latency = [0.001, 0.002]
            for lr in try_latency:
                for momentum in try_latency:
                    for weight_decay in try_hyperparameters['weight_decay']:
                        prm['lr'] = lr
                        prm['momentum'] = momentum
                        prm['weight_decay'] = weight_decay
                        if not analyze_dataset(None, prm):
                            continue
                        model.train()
                        optimizer = torch.optim.SGD(model.parameters(), lr=get_learning_rate(prm), momentum=get_momentum(prm), weight_decay=get_weight_decay(prm))
                        loss_fn = nn.CrossEntropy
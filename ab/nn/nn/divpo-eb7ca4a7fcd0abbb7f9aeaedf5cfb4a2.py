import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the guidance
        num_classes = out_shape[0]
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
        x = x.flatten(1)
        return self.classifier(x)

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(in_shape):
    return (3, 32, 32) if len(in_shape) == 4 else (32, 32, 3)

def learn(net, train_data):
    net.learn(train_data)

def count_params(net):
    return net.count_params()

def validate_shape(in_shape):
    return True  # This model does not require specific input shape validation

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_dropout(prm):
    return prm.get('dropout', 0.2)  # Default dropout rate for this model

def compute_output_shape(in_shape, out_shape):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    return (out_shape[0], in_channels, 32, 32)  # Adheres to the guidance

def get_model_size(net):
    return sum(p.numel() for p in net.parameters())

def create_model(in_shape, out_shape, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    if in_channels != 3:
        raise ValueError("Expected input channels to be 3, but got {}".format(in_channels))

    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    total_params = net.count_params()
    assert total_params <= 500000, "Total parameter count exceeds the limit: {} > 500000".format(total_params)
    return net

def get_best_hyperparameters(trial_results):
    # This model does not require hyperparameter optimization or custom analysis
    return None

def tune_hyperparameters(study, prm, train_data, valid_data):
    # This model does not require hyperparameter optimization or custom analysis
    return None

def train_and_validate_model(net, train_data, valid_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(net.parameters(), lr=get_learning_rate(prm), momentum=get_momentum(prm))
    
    net.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
        optimizer.step()
    
    net.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in valid_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = net(inputs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return correct / total
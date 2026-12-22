import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.device = device
    return net

def get_input_shape(dataset):
    # Since input shape is (batch, channels, height, width) for CIFAR-10,
    # we need to return (3, 32, 32) as channels-first (C, H, W)
    return (3, 32, 32)

def count_params(net):
    return net.count_params()

def get_optimal_height_width(height, width):
    # Edge-friendly aspect ratio preservation
    target_width = 32
    target_height = 32
    if height < width:
        scale = target_width / width
        new_height = int(height * scale)
        new_width = target_width
    else:
        scale = target_height / height
        new_width = int(width * scale)
        new_height = target_height
    return new_height, new_width

def get_model_size(net):
    # Compute the size of the model in MB
    param_bytes = sum(p.numel() * p.element_size() for p in net.parameters())
    return param_bytes / (1024 * 1024)

def closest_valid_hyperparameters(best_hyperparameters, prm):
    closest = {}
    for hp_name, hp_val in best_hyperparameters.items():
        if hp_name in prm:
            if isinstance(hp_val, list):
                # Find the closest value from the list
                diff = float('inf')
                for val in hp_val:
                    if abs(val - prm[hp_name]) < diff:
                        diff = abs(val - prm[hp_name])
                        closest_val = val
                closest[hp_name] = closest_val
            else:
                closest[hp_name] = prm.get(hp_name, hp_val)
        else:
            closest[hp_name] = hp_val
    return closest

def train_loop(net, train_data, prm):
    net = train_setup(net, prm)
    net.learn(train_data)
    return net

def learn_and_evaluate(net, train_data, test_data, prm):
    net = train_loop(net, train_data, prm)
    device = next(net.parameters()).device
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_data:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = net(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = correct / total
    return net, accuracy
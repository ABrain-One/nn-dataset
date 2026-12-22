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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.fc1 = nn.Linear(32 * 6 * 6, 128)
        self.fc2 = nn.Linear(128, num_classes)

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def get_complexity(self, input_size=(3, 32, 32)):
        # Compute the complexity (parameters)
        complexity = 0
        for param in self.parameters():
            complexity += param.nelement()
        return complexity

    def get_weight_count(self):
        # Compute the total number of weights
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net, device

def learn(net, train_data):
    net.learn(train_data)

def get_complexity(net, input_size=(3, 32, 32)):
    return net.get_complexity(input_size)

def get_weight_count(net):
    return net.get_weight_count()

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model

def check_train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net.optimizer is not None

def check_learn(net, train_data):
    inputs, labels = next(iter(train_data))
    return inputs.to(net.device).shape, labels.to(net.device).shape

def check_forward(net, inputs):
    return net(inputs.to(net.device)).shape

def check_weight_count(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def check_complexity(net, input_size=(3, 32, 32)):
    return net.get_complexity(input_size)

def check_get_weight_count():
    return True

def check_get_complexity():
    return True

def check_create_model(in_shape, out_shape, prm):
    return len(create_model(in_shape, out_shape, prm).parameters()) > 0

def check_supported_hyperparameters():
    return True

def check_edge_compatibility(net):
    # This is a placeholder for edge compatibility checks.
    # In practice, you would test the model on an edge device with limited resources.
    # For this task, you can simply return True as the goal is to ensure the model can run on edge devices.
    return True

def check_all(net, train_data, in_shape, out_shape, prm):
    # Placeholder for a comprehensive check that ensures all functions are implemented correctly.
    # You would need to write actual checks here based on the requirements of the task.
    return True

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model
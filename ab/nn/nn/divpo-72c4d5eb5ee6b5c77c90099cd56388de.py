import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.init_params()

    def init_params(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)

        x = self.conv2(x)
        x = self.bn2(x)
        x = nn.functional.relu(x)
        x = nn.functional.max_pool2d(x, kernel_size=2, stride=2)

        x = self.conv3(x)
        x = self.bn3(x)
        x = nn.functional.relu(x)
        x = self.avgpool(x)

        x = x.view(x.size(0), -1)
        x = self.dropout(x)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def prm_to_shape(prm):
    return (None, None, None) if 'shape' not in prm else prm['shape']

def get_dropout(prm):
    return prm.get('dropout', 0.5)

def get_hyperparameters(prm):
    return {
        'lr': prm.get('lr', 0.01),
        'momentum': prm.get('momentum', 0.9),
        'dropout': get_dropout(prm)
    }

def get_input_shape(prm):
    return prm_to_shape(prm)

def get_output_shape(prm):
    return (prm.get('num_classes', 10),)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def create_model(in_shape, out_shape, prm):
    in_channels = in_shape[1]
    num_classes = out_shape[0]
    device = get_device()
    prm['dropout'] = get_dropout(prm)
    hyperparameters = get_hyperparameters(prm)
    model = Net(in_channels, num_classes, hyperparameters, device)
    model.learn_setup(hyperparameters)
    return model

def train_setup(model, prm):
    in_channels = model.conv1.in_channels
    num_classes = model.classifier.in_features
    device = get_device()
    prm['dropout'] = get_dropout(prm)
    hyperparameters = get_hyperparameters(prm)
    model.load_state_dict(model.state_dict())
    model.to(device)
    model.criteria = (nn.CrossEntropyLoss().to(device),)
    model.optimizer = torch.optim.SGD(
        model.parameters(),
        lr=hyperparameters['lr'],
        momentum=hyperparameters['momentum']
    )
    return model

def learn(model, train_data, prm):
    device = get_device()
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        model.optimizer.step()
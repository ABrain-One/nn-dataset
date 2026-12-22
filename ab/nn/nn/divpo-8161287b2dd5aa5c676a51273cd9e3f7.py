import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — derive from in_shape
        num_classes = out_shape[0]  # number of target classes

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.fc1 = nn.Linear(128 * 6 * 6, 1024)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

parameters = {
    'lr': 0.01,
    'momentum': 0.9,
    'weight_decay': 0.0005
}

def train_setup(self, prm):
    self.optimizer = torch.optim.SGD(
        self.parameters(),
        lr=prm.get('lr', parameters['lr']),
        momentum=prm.get('momentum', parameters['momentum']),
        weight_decay=prm.get('weight_decay', parameters['weight_decay'])
    )

# Target model with given hyperparameters
class ImprovedNet(Net):
    def __init__(self, in_shape, out_shape, prm, device):
        super(ImprovedNet, self).__init__(in_shape, out_shape, prm, device)
        self._build(in_shape, out_shape, prm, device)

    def _build(self, in_shape, out_shape, prm, device):
        self.train_setup(prm)
        self.learn_data = None

    def learn(self, train_data):
        if self.learn_data is None:
            self.learn_data = train_data
        super(ImprovedNet, self).learn(self.learn_data)

    def _create_new_child(self, in_shape, out_shape, prm, device):
        class Child(ImprovedNet):
            def _build(self, in_shape, out_shape, prm, device):
                super(Child, self)._build(in_shape, out_shape, prm, device)
                self.extra_layer = nn.Conv2d(128, 128, kernel_size=3, padding=1)

            def forward(self, x):
                x = super(Child, self).forward(x)
                if self.training and x.requires_grad:
                    x.register_hook(lambda grad: torch.nn.functional.relu(grad) * 0.1)
                return x

        child_class_name = 'ImprovedNetChild_' + hex(abs(hash(str(self.state_dict()))))[2:15]
        Child = type(child_class_name, (Child,), {})
        child = Child(in_shape, out_shape, prm, device)
        child.load_state_dict(self.state_dict())
        return child

    def mutate(self, prm, device):
        child = self._create_new_child(self.in_shape, self.out_shape, prm, device)
        child.optimizer = torch.optim.SGD(
            child.parameters(),
            lr=prm.get('lr', child.get_default_hyperparameters()['lr']),
            momentum=prm.get('momentum', child.get_default_hyperparameters()['momentum']),
            weight_decay=prm.get('weight_decay', child.get_default_hyperparameters()['weight_decay'])
        )
        return child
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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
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
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_train_setup(model, prm):
    device = torch.device('cpu')
    dummy_in_shape = (3, 32, 32)
    dummy_out_shape = (10,)
    model.train_setup(prm)
    model.learn([(torch.zeros(1, *dummy_in_shape), torch.zeros(1, *dummy_out_shape))])
    return count_params(model) <= 500000

def prune_hyperparameters(prm, in_shape, out_shape, _):
    target_params = 500000
    device = torch.device('cpu')
    dummy_in_shape = (3, 32, 32)
    dummy_out_shape = (10,)
    best_loss = float('inf')
    best_prm = None
    candidates = {
        'lr': [0.01, 0.001, 0.0001],
        'momentum': [0.9, 0.8, 0.7]
    }

    for lr in candidates['lr']:
        for momentum in candidates['momentum']:
            try:
                model = Net(dummy_in_shape, dummy_out_shape, {'lr': lr, 'momentum': momentum}, device)
                if check_train_setup(model, prm):
                    params = count_params(model)
                    if params <= target_params and params >= best_loss:
                        best_loss = params
                        best_prm = {'lr': lr, 'momentum': momentum}
            except Exception as e:
                continue

    return best_prm if best_prm is not None else prm

def train_setup(model, prm):
    device = torch.device('cpu')
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = prune_hyperparameters(prm, in_shape, out_shape, model)
    model.train_setup(prm)

def get_model(in_shape, out_shape, prm):
    return Net(in_shape, out_shape, prm, device=torch.device('cpu'))

# Example in_shape and out_shape (you should generate these based on the dataset)
# in_shape = (3, 32, 32)
# out_shape = (10,)

# Generate prm dictionary with default or specified hyperparameters
# prm = {'lr': 0.01, 'momentum': 0.9}

# This will be called to create the model
# model = get_model(in_shape, out_shape, prm)
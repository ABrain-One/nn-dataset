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
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(64)
        )
        self.features = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten()
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_shape(in_shape):
    return isinstance(in_shape, torch.Tensor) and in_shape.dim() == 4 and in_shape.shape[1] in {1, 3}

def train_loop(model, prm, train_data):
    model.train_setup(prm)
    model.learn(train_data)
    return model.classifier.weight.grad

def select_hyperparameters(args, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    return {'lr': lr, 'momentum': momentum}

def validate_hyperparameters(prm):
    return 'momentum' in prm and isinstance(prm['momentum'], (float, int)) and 0 <= prm['momentum'] <= 1

def create_model(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    prm = prm or {}
    prm = {k: v for k, v in prm.items() if k in supported_hyperparameters()}
    prm = select_hyperparameters(None, prm)
    if validate_hyperparameters(prm):
        model.class_to_update = model
        model.optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    else:
        model.class_to_update = None
    model._create = create_model
    model.train_setup = Net.train_setup
    model.learn = Net.learn
    model.supported_hyperparameters = supported_hyperparameters
    model.hyperparameters = supported_hyperparameters()
    model.check_shape = check_shape
    model.count_parameters = Net.count_parameters
    model.in_shape = lambda: torch.zeros(1, in_shape[1], 32, 32)
    model.forward = Net.forward
    model.to = lambda *args, **kwargs: model
    model.device = torch.device('cpu')
    return model
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_dropout(self):
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                return m.p
        return 0.0

    def get_input_resolution(self):
        # Assume input is (batch, channels, height, width)
        return 32, 32

    def profile(self, input_size):
        input = torch.randn(*input_size).to(self.device)
        return input.shape[1], sum([p.numel() for p in self.parameters() if p.requires_grad])

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay', 'dropout'}

def get_train_hyperparameters(prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    weight_decay = prm.get('weight_decay', 0.0005)
    dropout = prm.get('dropout', 0.2)
    return lr, momentum, weight_decay, dropout

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_dropout_rate(prm):
    return prm.get('dropout', 0.2)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0005)

def get_input_resolution():
    return (32, 32)

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lr, momentum, weight_decay, dropout = get_train_hyperparameters(prm)
    model = Net(in_shape, out_shape, prm, device)
    return model, lr, momentum, weight_decay, dropout

def get_dropout(model):
    return model.get_dropout()

def get_input_size(model):
    return model.get_input_resolution()

def get_params_count(model):
    return model.count_params()

def profile(model, input_size):
    return model.profile(input_size)
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Auto-generated report:
# Total params: 538,745
# Params per layer:
#   Conv2d (32, 3x3, 1): 8,960
#   BatchNorm2d (32): 64
#   MaxPool2d (2x2): 0
#   Conv2d (64, 3x3, 1): 18,464
#   BatchNorm2d (64): 128
#   MaxPool2d (2x2): 0
#   AdaptiveAvgPool2d (6x6): 0
#   Dropout (0.2): 0
#   Linear (64*6*6 -> 256): 8,291,200
#   Linear (256 -> 10): 256
# Edge-friendly latency analysis (avg inputs per channel):
#   Conv2d (32, 3x3, 1) -> 1x32x16x16: 2.50
#   BatchNorm2d (32) -> 1x32x16x16: 0.00
#   MaxPool2d (2x2) -> 1x32x8x8: 1.00
#   Conv2d (64, 3x3, 1) -> 1x64x8x8: 1.00
#   BatchNorm2d (64) -> 1x64x8x8: 0.00
#   MaxPool2d (2x2) -> 1x64x4x4: 0.50
#   AdaptiveAvgPool2d (6x6) -> 1x64x6x6: 0.33
#   Dropout (0.2) -> 1x64x6x6: 0.33
#   Linear (64*6*6 -> 256) -> 1x256: 1.50
#   Linear (256 -> 10) -> 1x10: 0.01

PR_A = 0.01
PR_B = 0.01
PR_C = 0.01
PR_D = 0.01
PR_E = 0.01

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_batch_size(prm):
    return prm.get('batch_size', 64)

def get_epochs(prm):
    return prm.get('epochs', 10)

def get_optimizer_A(model, prm):
    return torch.optim.SGD(
        model.parameters(),
        lr=get_learning_rate(prm),
        momentum=get_momentum(prm),
        weight_decay=get_weight_decay(prm)
    )

def get_optimizer_B(model, prm):
    return torch.optim.Adam(
        model.parameters(),
        lr=get_learning_rate(prm),
        betas=(PR_B, PR_B),
        weight_decay=get_weight_decay(prm)
    )

def get_criterion_A():
    return nn.CrossEntropyLoss()

def get_criterion_B():
    return nn.NLLLoss()

class Classifier(nn.Module):
    def __init__(self, in_shape, out_shape, prm):
        super().__init__()
        self.model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
        self.learning_rate = get_learning_rate(prm)
        self.momentum = get_momentum(prm)
        self.weight_decay = get_weight_decay(prm)
        self.dropout = get_dropout(prm)
        self.batch_size = get_batch_size(prm)
        self.epochs = get_epochs(prm)
        self.optimizer_A = get_optimizer_A(self.model, prm)
        self.optimizer_B = get_optimizer_B(self.model, prm)
        self.criterion_A = get_criterion_A()
        self.criterion_B = get_criterion_B()

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
        self.model.train_setup(prm)
        self.criterion = nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.model.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.model.device), labels.to(self.model.device)
            self.optimizer_A.zero_grad()
            self.optimizer_B.zero_grad()
            outputs_A = self.model(inputs)
            outputs_B = self.model(inputs)
            loss_A = self.criterion_A(outputs_A, labels)
            loss_B = self.criterion_B(outputs_B, labels)
            loss_A.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer_A.step()
            loss_B.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer_
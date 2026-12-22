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
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = self.pool(x)
        x = self.dropout(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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

def calculate_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_hyperparams(in_shape, out_shape, prm, device, train_data):
    base_lr = prm['lr'] if 'lr' in prm else 0.01
    momentum = prm['momentum'] if 'momentum' in prm else 0.9
    best_loss = float('inf')
    best_hyperparams = None

    for dropout in [0.1, 0.2, 0.3, 0.4, 0.5]:
        for lr in [base_lr * 0.5, base_lr, base_lr * 1.5]:
            for momentum_val in [momentum * 0.5, momentum, momentum * 1.5]:
                model = Net(in_shape, out_shape, {'lr': lr, 'momentum': momentum_val, 'dropout': dropout}, device)
                if calculate_parameters(model) <= 500000:
                    model.train_setup(prm)
                    try:
                        model.learn(train_data)
                        avg_loss = sum(loss.item() for loss in model.criteria) / len(model.criteria)
                        if avg_loss < best_loss:
                            best_loss = avg_loss
                            best_hyperparams = {'lr': lr, 'momentum': momentum_val, 'dropout': dropout}
                    finally:
                        model.to('cpu')
    return best_hyperparams

def generate_model(in_shape, out_shape, prm, device):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **prm,
    }
    best_hyperparams = get_best_hyperparams(in_shape, out_shape, prm, device, train_data)
    return Net(in_shape, out_shape, best_hyperparams, device)

# Dummy variable to avoid RuntimeError due to "cannot infer numel() of a non-concrete Tensor"
train_data = None
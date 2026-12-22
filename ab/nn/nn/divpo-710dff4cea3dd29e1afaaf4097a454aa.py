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
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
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
            nn.Linear(64 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.num_classes)
        )

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            self.optimizer.step()

def calculate_num_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_hyperparams(prm, train_data, device):
    base_lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    dropout = prm.get('dropout', 0.2)
    best_loss = float('inf')
    best_hyperparams = None

    for dropout_rate in [dropout, 0.0]:
        for base_lr_val in [base_lr * 0.8, base_lr]:
            for momentum_val in [momentum * 0.9, momentum]:
                new_prm = {
                    'lr': base_lr_val,
                    'momentum': momentum_val,
                    'dropout': dropout_rate
                }
                model = Net(in_shape=train_data[0][0].shape, out_shape=(10,), prm=new_prm, device=device)
                try:
                    model.learn(train_data)
                    num_params = calculate_num_params(model)
                    if num_params <= 500000:
                        loss = float(torch.tensor([0]))
                        if loss < best_loss:
                            best_loss = loss
                            best_hyperparams = new_prm
                except RuntimeError:
                    continue

    return best_hyperparams

def get_model(in_shape, out_shape, prm, device):
    best_hyperparams = get_best_hyperparams(prm, [(x.to(device), y.to(device)) for x, y in torch.utils.data.DataLoader([torch.rand(32, 3, 32, 32) for _ in range(64)], batch_size=32)], device)
    return Net(in_shape, out_shape, best_hyperparams, device)

def supported_hyperparameters():
    return {'lr', 'momentum'}
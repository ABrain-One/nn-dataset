import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_hyperparams(prm, train_data, device):
    best_loss = float('inf')
    best_hyperparams = None
    for momentum in [0.8, 0.9]:
        for weight_decay in [0.0, 0.0005]:
            for dropout in [0.0, 0.5]:
                if dropout == 0.0 and weight_decay == 0.0:
                    # Use this branch for the base model
                    prm_copy = prm.copy()
                    prm_copy.update({'momentum': momentum})
                    model = Net(train_data.dataset.data[0].shape, train_data.dataset.classes, prm_copy, device)
                    params = count_params(model)
                    if params <= 500000:
                        model.train_setup(prm_copy)
                        loss = model.learn(train_data)
                        if loss < best_loss:
                            best_loss = loss
                            best_hyperparams = prm_copy
                else:
                    # Use this branch for dropout/weight_decay
                    prm_copy = prm.copy()
                    prm_copy.update({'momentum': momentum, 'dropout': dropout, 'weight_decay': weight_decay})
                    model = Net(train_data.dataset.data[0].shape, train_data.dataset.classes, prm_copy, device)
                    params = count_params(model)
                    if params <= 500000:
                        model.train_setup(prm_copy)
                        loss = model.learn(train_data)
                        if loss < best_loss:
                            best_loss = loss
                            best_hyperparams = prm_copy
    return best_hyperparams

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    best_hyperparams = get_best_hyperparams(prm, None, device)
    model = Net(in_shape, out_shape, best_hyperparams, device)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}
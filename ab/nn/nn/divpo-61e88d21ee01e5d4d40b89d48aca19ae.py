import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.avgpool(x)
        return self.classifier(x)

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
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_train_setup(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    assert isinstance(model, nn.Module)
    assert not any(m.training for m in model.children())
    assert not model.optimizer
    assert not model.criteria
    return model

def get_optimal_hyperparameters(in_shape, out_shape, prm, device):
    model = check_train_setup(in_shape, out_shape, prm, device)
    prm_base = {'lr': 0.01, 'momentum': 0.9}
    if 'weight_decay' in supported_hyperparameters():
        prm_base['weight_decay'] = 0.001
    if 'dropout' in supported_hyperparameters():
        prm_base['dropout'] = 0.5
    train_data = torch.utils.data.DataLoader(
        torch.nn.Module(),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False
    )
    model.train_setup(prm_base)
    max_params = 500000
    max_latency = 0.0  # edge-friendly
    best_hyperparams = None
    for lr in [0.01]:
        for momentum in [0.9]:
            if 'weight_decay' in prm_base:
                for weight_decay in [0.001, 0.0001]:
                    prm_try = {**prm_base, 'weight_decay': weight_decay}
                    model.learn(train_data)
                    params_try = count_params(model)
                    if params_try <= max_params:
                        best_hyperparams = prm_try
                        max_params = params_try
            if 'dropout' in prm_base:
                for dropout in [0.2, 0.3]:
                    prm_try = {**prm_base, 'dropout': dropout}
                    model.learn(train_data)
                    params_try = count_params(model)
                    if params_try <= max_params and max_latency <= 0.0:
                        best_hyperparams = prm_try
                        max_params = params_try
    return best_hyperparams or prm_base

def generate_prm():
    prm = get_optimal_hyperparameters(
        in_shape=(3, 32, 32),
        out_shape=(10,),
        prm={'dropout': 0.2, 'weight_decay': 0.001},
        device='cpu'
    )
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    return prm

def get_model(in_shape, out_shape, prm, device):
    prm = generate_prm()
    return Net(in_shape, out_shape, prm, device)
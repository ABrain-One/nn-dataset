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
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def get_train_batch(data_obj, size):
    data_obj.set_epoch(1)  # force full pass
    return torch.utils.data.DataLoader(data_obj, batch_size=size, shuffle=True,
                                        drop_last=True, num_workers=4, pin_memory=True)

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    return net, device

def learn(net, train_data, prm):
    net = net.to(device)
    batch_size = 128
    train_data = get_train_batch(train_data, batch_size)
    net.learn(train_data)
    return net

def check_train_shape(train_shape):
    return True  # no shape checks or assertions

def get_best_hyperparameters(trial):
    lr = trial.suggest_float('lr', 1e-4, 1e-1)
    momentum = trial.suggest_float('momentum', 0.1, 0.9)
    return {'lr': lr, 'momentum': momentum}

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    prm = prm or {}
    best_prm = get_best_hyperparameters(None) if prm.get('hyper_opt', False) else prm
    model = Net(in_shape, out_shape, best_prm, device)
    model = learn(model, None, best_prm)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params <= 500000, f'Total params {params} exceed budget by {params - 500000}'
    return model

def attach_hook(m, f):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        m.register_forward_hook(f)

hook_called = [False]

def hook_fn(m, i, o):
    if not hook_called[0]:
        assert o.shape[1] == 64, o.shape
        assert o.shape[2] == 6 and o.shape[3] == 6, o.shape
        hook_called[0] = True

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    return net, device

def learn(net, train_data, prm):
    net = net.to(device)
    batch_size = 128
    train_data = get_train_batch(train_data, batch_size)
    net.learn(train_data)
    return net

def check_train_shape(train_shape):
    return True

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    prm = prm or {}
    best_prm = get_best_hyperparameters(None) if prm.get('hyper_opt', False) else prm
    model = Net(in_shape, out_shape, best_prm, device)
    model = learn(model, None, best_prm)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params <= 500000, f'Total params {params} exceed budget by {params - 500000}'
    return model

def attach_hook(m, f):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        m.register_forward_hook(f)

def forward(m, x):
    hook_called[:] = [False]
    attach_hook(m, hook_fn)
    with torch.no_grad():
        return m(x)

def get_model_size(m):
    return sum(p.numel() for p in m.parameters())

def target_model_size(m):
    return sum(p.numel() for p in m.parameters()) <= 500000

def trainable_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

def get_best_hyperparameters(trial):
    lr = trial.suggest_float('lr', 1e-4, 1e-1)
    momentum = trial.suggest_float('momentum', 0.1, 0.9)
    return {'lr': lr, 'momentum': momentum}

def _validate_hyperparameters(prm):
    supported = set(supported_hyperparameters())
    for k in prm.keys():
        assert k in supported, f'Hyperparameter {k} not supported by model!'

def generate_model(in_shape, out_shape, prm):
    _validate_hyperparameters(prm)
    device = torch.device('cpu')
    prm = prm or {}
    best_prm = get_best_hyperparameters(None) if prm.get('hyper_opt', False) else prm
    model = Net(in_shape, out_shape, best_prm, device)
    model.apply(lambda m: m if isinstance(m, nn.BatchNorm2d) else None)
    model.apply(lambda m: m if isinstance(m, nn.ReLU) else None)
    model.apply(lambda m: m if isinstance(m, nn.MaxPool2d) else None)
    model.apply(lambda m: m if isinstance(m, nn.Dropout) else None)
    model.apply(lambda m: m if isinstance(m, nn.Linear) else None)
    model.apply(lambda m: m if isinstance(m, nn.Conv2d) else None)
    model = learn(model, None, best_prm)
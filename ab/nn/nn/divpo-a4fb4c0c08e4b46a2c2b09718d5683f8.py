import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # follow the guide; this is always 3 for CIFAR-10
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.pool(self.bn1(self.conv1(x)))
        x = self.pool(self.bn2(self.conv2(x)))
        x = self.pool(self.bn3(self.conv3(x)))
        x = self.avgpool(x)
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
            self.optimizer.step()

    def get_complexity(self):
        return sum(p.numel() for p in self.parameters())

def train_validate_model(model, train_data, prm):
    model.train_setup(prm)
    for inputs, labels in train_data:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()
    return model

def get_best_hyperparams(train_data, prm):
    best_loss = float('inf')
    best_hyperparams = None
    for lr in [0.01, 0.001]:
        for momentum in [0.9, 0.8]:
            new_prm = prm.copy()
            new_prm['lr'] = lr
            new_prm['momentum'] = momentum
            model = Net(in_shape=train_data[0][0].shape, out_shape=(10,), prm=new_prm, device=torch.device('cpu'))
            try:
                model = train_validate_model(model, train_data, new_prm)
                loss = sum(p.numel() for p in model.parameters())
                if loss < best_loss:
                    best_loss = loss
                    best_hyperparams = new_prm
            except RuntimeError as e:
                print(f"RuntimeError with lr={lr}, momentum={momentum}: {e}")
                continue
    return best_hyperparams

def generate_unique_model(in_shape, out_shape, prm):
    device = torch.device('cpu')  # this will be overridden if edge-friendly
    best_hyperparams = get_best_hyperparams(train_data=[(in_shape, torch.randn(1, *in_shape[1:]))], prm=prm)
    model = Net(in_shape=in_shape, out_shape=out_shape, prm=best_hyperparams, device=device)
    return model, best_hyperparams, model.get_complexity()

def get_edge_friendly_shape(in_shape):
    edge_friendly_shape = [3, 32, 32]  # C, H, W
    return tuple(edge_friendly_shape)

def edge_friendly_in_shape(in_shape):
    return get_edge_friendly_shape(in_shape)

def edge_friendly_out_shape(in_shape):
    return (10,)

def edge_friendly_hyperparameters():
    return {'lr', 'momentum'}

def edge_friendly_complexity_limit(in_shape, out_shape):
    return 500000

def train_edge_friendly_model(in_shape, out_shape, prm):
    prm = prm.copy()
    prm.setdefault('dropout', 0.5)
    prm.setdefault('momentum', 0.8)
    prm.setdefault('lr', 0.001)

    in_shape = edge_friendly_in_shape(in_shape)
    out_shape = edge_friendly_out_shape(out_shape)
    complexity_limit = edge_friendly_complexity_limit(in_shape, out_shape)
    prm['complexity_limit'] = complexity_limit
    prm['hyperparameters'] = edge_friendly_hyperparameters()

    model, prm, complexity = generate_unique_model(in_shape, out_shape, prm)
    assert complexity <= complexity_limit, f"Model complexity {complexity} exceeds edge-friendly limit {complexity_limit}"
    return model

def edge_friendly_data_loader(dataset):
    return torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

def edge_friendly_train_setup(model, prm):
    model.to(model.device)
    model.criteria = (nn.CrossEntropyLoss().to(model.device),)
    optimizer_class = torch.optim.SGD if 'momentum' in prm else torch.optim.Adam
    model.optimizer = optimizer_class(model.parameters(), lr=prm['lr'])

def train_loop(train_data, prm):
    model = train_edge_friendly_model(in_shape=train_data[0][0].shape, out_shape=(10,), prm=prm)
    edge_friendly_train_setup(model, prm)
    edge_friendly_loader = edge_friendly_data_loader(train_data)
    edge_friendly_train_validate_model(model, edge_friendly_loader, prm)
    return model

def edge_friendly_train_validate_model(model, edge_friendly_loader, prm):
    model.train()
    for inputs, labels in edge_friendly_loader:
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def edge_friendly_model_to_device(model, device):
    return model.to(device)

def edge_friendly_model_to_script(model):
    return torch.jit.script(model)

def edge_friendly_model_to_bytes(model_script):
    return model_script.save()
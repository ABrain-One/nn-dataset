import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # this is 3 for RGB
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(in_shape, prm, device):
    model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    dummy_input = torch.randn(1, in_channels, 32, 32)
    model.train_setup(prm)
    total_params = count_params(model)
    best_channels = None
    best_params = float('inf')
    for channels in [16, 32, 64]:
        model.conv1 = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
        model.to(device)
        dummy_input = dummy_input.to(device)
        model.eval()
        with torch.no_grad():
            output = model(dummy_input)
        new_params = count_params(model)
        if new_params < best_params and total_params + new_params <= 500000:
            best_channels = channels
            best_params = new_params
    return best_channels

def fetch_best_channels(in_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return get_best_channels(in_shape, prm, device)

def get_final_layer_channels(in_shape, prm):
    best_channels = fetch_best_channels(in_shape, prm)
    return best_channels or 32

def allowed_hyperparameters():
    return {'lr', 'momentum'}

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_in_channels(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def train_setup(self, prm):
    self.learning_rate = get_learning_rate(prm)
    self.momentum = get_momentum(prm)
    self.dropout = get_dropout(prm)
    self.in_channels = get_in_channels(self.in_shape)

def final_layer_channels(self):
    return get_final_layer_channels(self.in_shape, self.prm)

def optimal_channels(self):
    return fetch_best_channels(self.in_shape, self.prm)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_hyperparameters(self):
    return {'lr': self.learning_rate, 'momentum': self.momentum}

def learn(self, train_data):
    self.model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        self.optimizer.zero_grad()
        outputs = self.model(inputs)
        loss = self.criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

def train_setup(self, prm):
    self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    self.learning_rate = get_learning_rate(prm)
    self.momentum = get_momentum(prm)
    self.dropout = get_dropout(prm)
    self.in_channels = get_in_channels(self.in_shape)
    self.model = self.create_model()
    self.criterion = nn.CrossEntropyLoss().to(self.device)
    self.optimizer = torch.optim.SGD(
        self.model.parameters(),
        lr=self.learning_rate,
        momentum=self.momentum
    )
    self.model.to(self.device)

def create_model(self):
    final_channels = self.final_layer_channels()
    return Net(
        in_shape=self.in_shape,
        out_shape=(self.num_classes,),
        prm={'dropout': self.dropout},
        device=self.device
    )

def learn(self, train_data):
    self.model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        self.optimizer.zero_grad()
        outputs = self.model(inputs)
        loss = self.criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

def train(self, train_data):
    self.train_setup(self.prm)
    self.learn(train_data)
    self.optimizer.zero_grad()
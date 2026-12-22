import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Define a dummy input with channels-first (C, H, W) shape
        # and trace through the stem to find the output spatial dimensions
        dummy_input = torch.zeros(1, in_channels, 32, 32, device=self.device)
        with torch.no_grad():
            intermediate = self.stem(dummy_input)
        return tuple(intermediate.shape[2:])  # return (H, W) only

    def get_output_shape(self):
        return (self.classifier[-1].out_features, self.classifier[-1].in_features)

    def get_eval_model(self):
        return nn.Sequential(*list(self.children())[:-1]).to(self.device)

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_train_data(dataset, batch_size):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

def learn(net, train_data):
    net.learn(train_data)

def count_params(net):
    return net.count_params()

def get_input_resolution(net):
    return net.get_input_resolution()

def get_output_shape(net):
    return net.get_output_shape()

def get_eval_model(net):
    return net.get_eval_model()

def get_best_lr(net, prm, train_data):
    optimizer = torch.optim.SGD(net.parameters(), lr=1.0)
    criterion = nn.CrossEntropyLoss()
    device = next(net.parameters()).device
    net.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        if optimizer.param_groups[0]['lr'] > 0.0001:
            return optimizer.param_groups[0]['lr']
    return 0.0001

def create_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **{k: v for k, v in prm.items() if k in supported_hyperparameters()}
    }
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return model

def get_learning_rate(net, prm):
    return net.get_learning_rate(prm)

def get_input_channels(in_shape):
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def get_output_size(out_shape):
    return out_shape[0]

def get_dropout_value(prm):
    return prm.get('dropout', 0.2)

def get_best_dropout(net, prm):
    prm['dropout'] = 0.0
    best_dropout = get_dropout_value(prm)
    best_error = float('inf')
    for dropout in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        prm['dropout'] = dropout
        model = Net(in_shape=net.get_input_resolution(),
                    out_shape=net.get_output_shape(),
                    prm=prm,
                    device=torch.device('cpu'))
        train_data = get_train_data(CIFAR10(root='.', train=True, download=True,
                                            transform=Compose([
                                                RandomResizedCrop(size=32),
                                                RandomHorizontalFlip(),
                                                ToTensor(),
                                                Normalize(mean=[0.4914, 0.4822, 0.4465],
                                                         std=[0.2023, 0.1994, 0.2010])
                                            ])),
                                    batch_size=64)
        try:
            model.to(torch.device('cpu'))
            error = train_eval_model(model, train_data, prm, epochs=1)
            if error < best_error:
                best_error = error
                best_dropout = dropout
        except Exception as e:
            print(f"Dropout {dropout} failed with error: {e}")
    return best_dropout

def train_eval_model(model, train_data, prm, epochs):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm['momentum'])
    model.train()
    for _ in range(epochs):
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_validate_model(model, train_data, prm):
    model.train_setup(prm)
    total_params = count_parameters(model)
    print(f'Total Parameters: {total_params}')
    if total_params > 500000:
        print('Exceeded parameter limit.')
        return None
    try:
        model.learn(train_data)
        return model
    except RuntimeError as e:
        print(f'RuntimeError during training: {e}')
        return None

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return train_validate_model(model, None, prm)
                                                          
def get_optimal_hyperparameters(in_shape, out_shape, prm):
    base_lr = 0.01
    max_momentum = 0.9
    weight_decay_candidates = [0.0001, 0.0005]
    
    best_model = None
    best_val_acc = 0.0
    for lr in [0.01]:  # Fixed learning rate for this model
        for momentum in [0.9] if 'momentum' in prm else [0.0]:
            for weight_decay in weight_decay_candidates:
                if prm.get('momentum', momentum) <= max_momentum:
                    prm['lr'] = lr
                    prm['momentum'] = momentum
                    prm['weight_decay'] = weight_decay
                    model = generate_model(in_shape, out_shape, prm)
                    if model is not None:
                        val_acc = evaluate_model(model, validation_data)
                        if val_acc > best_val_acc:
                            best_val_acc = val_acc
                            best_model = model
    return best_model, prm

def evaluate_model(model, validation_data):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in validation_data:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_model_config(in_shape, out_shape, prm):
    prm = prm.copy()
    prm.setdefault('lr', 0.01)
    prm.setdefault('momentum', 0.9)
    prm.setdefault('weight_decay', 0.0005)
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    if in_channels not in {3, 1}:
        raise ValueError(f"Unsupported number of input channels: {in_channels}")
    prm['channels'] = in_channels
    return prm

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    model.criteria = (criterion.to(device),)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
        weight_decay=prm.get('weight_decay', 0.0005)
    )
    model.optimizer = optimizer

def learn(model, train_data):
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def create_model(in_shape, out_shape, prm):
    prm = get_model_config(in_shape, out_shape, prm)
    in_channels = prm.pop('channels')
    model_cls = Net if in_channels == 3 else Conv2dFixedInput
    model = model_cls(in_channels=in_channels, in_shape=in_shape, out_shape=out_shape, prm=prm, device=torch.device('cpu'))
    train_setup(model, prm)
    return model

def optimize_hyperparameters(in_shape, out_shape, prm):
    prm = prm.copy()
    if 'channels' not in prm:
        prm['channels'] = 3
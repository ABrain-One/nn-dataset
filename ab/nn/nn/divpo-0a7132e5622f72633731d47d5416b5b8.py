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
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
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
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

# Auto-generated template to ensure full module coverage.
def get_parent_module(base_module, module_name):
    """Extract the parent module for the specified module."""
    module_list = list(base_module.children())
    if len(module_list) > 0:
        # If there are child modules, the parent is the base_module itself
        return base_module
    else:
        # If there are no child modules, the parent is the module's parent
        return base_module._modules[module_name]._modules[module_name]

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_projection = stride != 1 or in_channels != out_channels * expansion
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_channels * expansion, out_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=out_channels * expansion, bias=False),
            nn.BatchNorm2d(out_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(out_channels * expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.projection = None
        if self.use_projection:
            self.projection = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        if self.use_projection:
            return nn.functional.relu6(self.block(x) + self.projection(x))
        else:
            return nn.functional.relu6(self.block(x))

    def get_parent_block(self):
        return get_parent_module(self, "Block")

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_weight_decay(prm):
    return prm.get('weight_decay', 0.0005)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def get_batch_size(prm):
    return prm.get('batch_size', 64)

def validate_hyperparameters(prm):
    allowed_hyperparameters = {'lr', 'momentum', 'weight_decay', 'dropout', 'batch_size'}
    for hp in prm.keys():
        if hp not in allowed_hyperparameters:
            raise ValueError(f"Invalid hyperparameter: {hp}")

def train_setup(model, prm):
    validate_hyperparameters(prm)
    learning_rate = get_learning_rate(prm)
    momentum = get_momentum(prm)
    weight_decay = get_weight_decay(prm)
    dropout = get_dropout(prm)
    batch_size = get_batch_size(prm)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    criteria = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum,
        weight_decay=weight_decay
    )
    
    return model, criteria, optimizer, device, batch_size

def train_loop(model, data_loader, criteria, optimizer, device):
    model.train()
    for inputs, labels in data_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criteria(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

def train(model, prm, train_data):
    model, criteria, optimizer, device, batch_size = train_setup(model, prm)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    train_loop(model, train_loader, criteria, optimizer, device)

def get_model_complexity_info(model, input_size):
    # This function returns the number of parameters and the complexity in terms of multiplications
    flops = torchvision.models.get_model_complexity_info(model, input_size)
    return flops

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_size_limit = 500000
    
    # Define the base class for the model
    class _Model(nn.Module):
        def __init__(self, in_shape, out_shape, prm):
            super(_Model, self).__init__()
            self.features = self.build_features(in_shape, prm)
            self.classifier = self.build_classifier
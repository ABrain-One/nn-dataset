import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.expansion = expansion
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * expansion, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * expansion)
        
        self.relu = nn.ReLU(inplace=True)
        
        if stride != 1 or in_channels != out_channels * expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * expansion)
            )
        else:
            self.downsample = nn.Sequential()
            
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            identity = self.downsample(identity)
            
        out += identity
        out = self.relu(out)
        
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 32),
            Block(32, 64, stride=2),
            Block(64, 64),
            Block(64, 128, stride=2),
            Block(128, 128),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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

    def get_learning_rate(self):
        return self.learning_rate

def check_shape(shape):
    return shape[-2:] == (32, 32)

def get_equivalent_channels(in_channels):
    return 32

def get_equivalent_height_width(height, width):
    return (32, 32)

def get_equivalent_resolution(in_shape):
    if isinstance(in_shape, torch.Tensor):
        in_shape = in_shape.shape
    height, width = in_shape[-2:]
    return (32, 32)

def get_out_channels(model):
    return 32

def get_out_height_width(model):
    return (32, 32)

def get_total_params(model):
    return sum(p.numel() for p in model.parameters())

def make_model_for_shape(in_shape, out_shape, prm, device):
    in_channels = get_equivalent_channels(in_shape)
    height, width = get_equivalent_resolution(in_shape)[-2:]
    
    return Net(
        in_shape=(in_channels, height, width),
        out_shape=out_shape,
        prm=prm,
        device=device
    )

def get_best_channels(trial):
    return trial.suggest_int('channels', 32, 64)

def get_best_dropout(trial):
    return trial.suggest_float('dropout', 0.1, 0.5)

def get_best_learning_rate(trial):
    return trial.suggest_loguniform('lr', 1e-4, 1e-1)

def get_best_momentum(trial):
    return trial.suggest_uniform('momentum', 0.8, 0.99)

def make_optimizer(model, prm, device):
    best_channels = get_best_channels(prm)
    best_dropout = get_best_dropout(prm)
    best_lr = get_best_learning_rate(prm)
    best_momentum = get_best_momentum(prm)
    
    in_shape = (best_channels, 32, 32)
    out_shape = (10,)
    
    model = make_model_for_shape(in_shape, out_shape, prm, device)
    model.to(device)
    
    return model.optimizer

def train_setup(model, prm, device):
    best_channels = get_best_channels(prm)
    best_dropout = get_best_dropout(prm)
    best_lr = get_best_learning_rate(prm)
    best_momentum = get_best_momentum(prm)
    
    in_shape = (best_channels, 32, 32)
    out_shape = (10,)
    
    model = make_model_for_shape(in_shape, out_shape, prm, device)
    model.to(device)
    model.train_setup(prm)
    
    return model
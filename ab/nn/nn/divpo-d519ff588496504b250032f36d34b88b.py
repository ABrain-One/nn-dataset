import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.in_channels = in_channels
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self):
        return self.learning_rate

    def get_momentum(self):
        return self.momentum

    def to_deploy(self):
        return self.fuse_modules()[0]

    def fuse_modules(self):
        fused_modules = []
        for i, (name, module) in enumerate(self.named_children()):
            if i == 0:  # Skip the first Conv2d (handled separately)
                continue
            fused_module = torch.jit.script(module)
            fused_modules.append(fused_module)
        return fused_modules

    def get_input_resolution(self):
        # The input resolution for the fused script modules
        # This is a placeholder value, you need to implement the logic to calculate the actual input resolution
        return 6  # This will be replaced with the correct input resolution

    def get_output_resolution(self):
        # The output resolution for the fused script modules
        # This is a placeholder value, you need to implement the logic to calculate the correct output resolution
        return 6  # This will be replaced with the correct output resolution

    def get_resource_report(self):
        # Report the number of layers and the total number of parameters
        total_params = self.count_params()
        num_layers = len(list(self.children()))
        return {
            'num_layers': num_layers,
            'total_params': total_params,
            'input_resolution': self.get_input_resolution(),
            'output_resolution': self.get_output_resolution(),
        }

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    return model, prm['lr']

def get_resource_report(model):
    return model.get_resource_report()

def count_params(model):
    return model.count_params()

def get_input_resolution(model):
    return model.get_input_resolution()

def get_output_resolution(model):
    return model.get_output_resolution()

def get_deploy_module(model):
    return model.to_deploy()

def get_learning_rate(model):
    return model.get_learning_rate()

def get_momentum(model):
    return model.get_momentum()

def evaluate_loss(model, data_loader):
    model.eval()
    total_loss = 0
    total_samples = 0
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            total_loss += loss.item() * inputs.size(0)
            total_samples += inputs.size(0)
    return total_loss / total_samples

def train_loop(model, prm, train_loader):
    model.train()
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = nn.CrossEntropyLoss()(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()
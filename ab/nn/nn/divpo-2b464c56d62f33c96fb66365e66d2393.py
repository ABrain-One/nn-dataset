import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        
        self.layer1 = nn.Sequential(
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer2 = nn.Sequential(
            Block(32, 64, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer3 = nn.Sequential(
            Block(64, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer4 = nn.Sequential(
            Block(128, 256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        
        self.classifier = nn.Linear(256 * 6 * 6, out_shape[0])
        
        self.criteria = nn.CrossEntropyLoss()
        self.optimizer = None

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = self.criteria.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

def check_trace_support(model):
    # This function is used to check if the model supports tracing
    # It is not an expected part of the model definition and should not be modified
    traceable_modules = (
        nn.ConvTranspose2d, nn.Conv2d, nn.BatchNorm2d,
        nn.Linear, nn.ReLU, nn.MaxPool2d, nn.AvgPool2d,
        nn.Dropout, nn.Dropout2d, nn.Identity
    )
    supported_modules = {m.__name__ for m in traceable_modules}
    module_names = [name for name, _ in model.named_children()]
    module_types = [child.__class__.__name__ for child in model]
    if module_names != module_types:
        return False, 'Child module names do not match module types.'
    return all(m in supported_modules for m in module_types), \
           f"Unsupported module type(s): {[m for m in module_types if m not in supported_modules]}"

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_model_complexity_info(model, input_size, device='cpu'):
    input = torch.randn(input_size).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    macs, params = profile(model, inputs=(input,), verbose=False)
    return total_params, macs

def create_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    if not check_trace_support(model)[0]:
        raise ValueError('The model contains unsupported layers.')
    return model

def calculate_flops(model, input_size):
    input_tensor = torch.zeros(input_size, device=device)
    flops, _ = get_model_complexity_info(model, input_size, device)
    return flops

def train_setup(model, prm):
    model.train_setup(prm)
    return model

def learn(model, train_data):
    model.learn(train_data)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}

def validate_hyperparameters(prm):
    for hp in prm:
        assert hp in supported_hyperparameters(), f"Unknown hyperparameter: {hp}"

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Dummy input to infer expected input shape (C x H x W)
dummy_input = torch.randn(1, 3, 32, 32)

def supported_hyperparameters():
    return {'lr', 'momentum'}

def net_from_tiny_vgg(in_shape, out_shape, prm):
    validate_hyperparameters(prm)
    learning_rate = get_learning_rate(prm)
    momentum = get_momentum(prm)
    
    class TinyVGG(nn.Module):
        def __init__(self, in_channels, num_classes):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            )
            self.classifier = nn.Sequential(
                nn.Dropout(p=0.5),
                nn.Linear(128 * 16 * 16, 4096),
                nn.ReLU(inplace=True),
                nn.Dropout(p=0.5),
                nn.Linear(4096, num_classes)
            )

        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x

    class Net(nn.Module):
        def __init__(self, in_shape, out_shape, prm, device):
            super().__init__()
            self.device = device
            self.tiny_vgg = TinyVGG(in_shape[1], out_shape[0])
            self.criteria = nn.CrossEntropyLoss().to
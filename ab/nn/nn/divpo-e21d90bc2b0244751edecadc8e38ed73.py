import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape
        self.num_classes = out_shape[0]
        self.features = nn.Sequential(
            Block(self.in_channels, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 512),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(512, self.num_classes)
        
        self._set_training_attrs(prm)
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
    
    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
    
    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def _set_training_attrs(self, prm):
        self.on_train = True
        self.training = True

def check_train_state(model, device):
    # Ensure model is in correct mode
    if isinstance(model, Net):
        model.device = device
        return model
    elif not isinstance(model, nn.Module):
        raise ValueError("model must be a nn.Module, but got {}. Please make sure you are passing a valid PyTorch model.".format(type(model)))
    return Net(in_shape=(3, 32, 32), out_shape=(100,), prm={'lr': 0.01, 'momentum': 0.9}, device=device)

def load_and_prepare_model():
    model = Net(in_shape=(3, 32, 32), out_shape=(100,), prm={'lr': 0.01, 'momentum': 0.9}, device=None)
    return model

def allocate_and_prepare_model(device):
    model = Net(in_shape=(3, 32, 32), out_shape=(100,), prm={'lr': 0.01, 'momentum': 0.9}, device=device)
    return check_train_state(model, device)

def create_model(in_shape, out_shape, prm):
    """
    Creates the neural network model.
    Args:
        in_shape (tuple): Tuple with the structure of the input shape
            (N, C, H, W) for channels-first data, or (N, H, W, C)
            for channels-last / RGB data.
        out_shape (tuple): The shape of the output layer (# of classes).
        prm (dict): Dictionary with hyperparameters for the model.
    Returns:
        nn.Module: The constructed model.
    """
    model = load_and_prepare_model()
    for param in model.parameters():
        param.requires_grad = True
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
    }
    return model

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
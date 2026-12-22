import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer2 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer3 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

def get_train_batch(train_data, batch_size):
    return torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return device

def learn(net, train_data, batch_size=64):
    train_loader = get_train_batch(train_data, batch_size)
    for inputs, labels in train_loader:
        net.learn((inputs, labels))

def count_params(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)

def get_model_size(net):
    return sum(p.numel() for p in net.parameters())

def train_loop(net, prm, train_data):
    device = train_setup(net, prm)
    learn(net, train_data, batch_size=64)
    return net

def evaluate_model(model, in_shape, out_shape, prm):
    # Dummy input to determine correct input channels for the first conv layer
    dummy_input = torch.randn(1, in_shape[1], 32, 32)
    model.eval()
    with torch.no_grad():
        traceable_model = torch.jit.trace(model, dummy_input)
    return count_params(model) <= 500000 and get_model_size(traceable_model) <= 500000

def create_model(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    dummy_input = torch.randn(1, in_shape[1], 32, 32)
    net.eval()
    net = torch.jit.script(net)
    return net

def main():
    # Dummy output shape for the current task (should be updated if the model supports class regression)
    out_shape = (10,)
    prm = {'lr': 0.01, 'momentum': 0.9}
    
    # Derive the correct input channels from the input shape (C, H, W)
    in_shape = (3, 32, 32)  # This will be (batch, channels, height, width) for the dataset
    
    # Generate an example of the first conv layer input channels
    first_conv_channels = in_shape[1]
    
    # The model will be evaluated with this input shape (C, H, W)
    model_in_shape = (first_conv_channels, 32, 32)
    
    # Generate a random 32x32x3 dummy input for shape validation
    dummy_input = torch.randn(*model_in_shape)
    
    # Define a dummy out_shape for the current task (should be updated if the model supports class regression)
    out_shape = (10,)
    
    # Generate a random prm dictionary for the current task
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        'dropout': 0.1,
        'batch_size': 64
    }
    
    # The model will be evaluated with this input shape (C, H, W)
    model_in_shape = (first_conv_channels, 32, 32)
    
    # Generate a random 32x32x3 dummy input for shape validation
    dummy_input = torch.randn(*model_in_shape)
    
    # Define a dummy out_shape for the current task (should be updated if the model supports class regression)
    out_shape = (10,)
    
    # Generate a random prm dictionary for the current task
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        'dropout': 0.1,
        'batch_size': 64
    }
    
    # The model will be evaluated with this input shape (C, H, W)
    model_in_shape = (first_conv_channels, 32, 32)
    
    # Generate a random 32x32x3 dummy input for shape validation
    dummy_input = torch.randn(*model_in_shape)
    
    # Define
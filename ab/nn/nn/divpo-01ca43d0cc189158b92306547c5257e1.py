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
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Generate a synthetic in_shape (for validation)
# This is an edge case, and should not be used to define the first conv's input channels.
# in_shape = (3, 32, 32)  # channels-first (C, H, W)

def check_shape(prm):
    return True

def get_volume(shape):
    return 1 if len(shape) < 2 else shape[0]

def get_channels(shape):
    return 1 if len(shape) < 3 else shape[1]

def get_spatial_shape(shape):
    return (1, 1) if len(shape) < 3 else (shape[2], shape[3])

def get_output_shape(in_shape, prm, default_channels=32):
    in_channels = get_channels(in_shape)
    spatial = get_spatial_shape(in_shape)
    out_channels = prm.get('out_channels', default_channels)
    out_shape = (out_channels, *spatial)
    return out_shape

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(model, prm):
    device = torch.device('cpu')
    model.train_setup(prm)
    return model, prm, device

def learn(model, train_data, prm):
    model.learn(train_data)
    return model

def get_model(in_shape, out_shape, prm):
    prm = {**prm, 'out_channels': 32}
    net_size = prm.get('net_size', 0.5)
    prm['out_channels'] = int(32 * net_size)
    prm['dropout'] = 0.5 if prm.get('dropout_rate', 0) > 0 else None
    prm['momentum'] = 0.9
    prm['lr'] = 0.01
    model = Net(in_shape, out_shape, prm, torch.device('cpu'))
    prm['momentum'] = 0.9
    prm['lr'] = 0.01
    return model

def get_best_channels(in_shape, out_shape, prm):
    prm = {**prm, 'out_channels': 32}
    net_size = prm.get('net_size', 0.5)
    prm['out_channels'] = int(32 * net_size)
    prm['dropout'] = 0.5 if prm.get('dropout_rate', 0) > 0 else None
    prm['momentum'] = 0.9
    prm['lr'] = 0.01
    model = Net(in_shape, out_shape, prm, torch.device('cpu'))
    prm['momentum'] = 0.9
    prm['lr'] = 0.01
    return count_params(model)

def validate_shape(in_shape, out_shape, prm):
    in_channels = get_channels(in_shape)
    valid_in_channels = [3, 1]  # Valid input channels for RGB and grayscale
    if in_channels not in valid_in_channels:
        raise ValueError(f"Invalid number of input channels: {in_channels}. Supported channels are {valid_in_channels}.")
    return True

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_dropout_rate(prm):
    return prm.get('dropout_rate', 0.2)

def get_pruned_model(model):
    # Parameters for the pruned model
    target_params = 500000
    pruned_model = model.to('cpu')
    total_params = sum(p.numel() for p in pruned_model.parameters() if p.requires_grad)
    num_pruned_params = total_params - target_params

    # Prune the model based on the number of parameters to reach the target size
    for param in pruned_model.parameters():
        if param.requires_grad and num_pruned_params > 0:
            # Prune the parameter in a way that reduces the total number of parameters
            # This is a placeholder logic and needs to be implemented based on the model structure
            # For simplicity, we will just set the parameter to zero
            param.data.zero_()
            num_pruned_params -= param.numel()

    return pruned_model

def prune_model(model, target_params):
    # Parameters for the pruned model
    pruned_model = model.to('cpu')
    total_params = sum(p.numel() for p in pruned_model.parameters() if p.requires_grad)
    num_pruned_params = total_params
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
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(Block(out_channels, out_channels, 1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.flatten(1)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.downsample = nn.Sequential()

    def forward(self, x):
        identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out

def check_device(device):
    device_can_train = 'cuda' in device.type and torch.cuda.is_available()
    return device if device_can_train else torch.device('cpu')

def train_setup(prm):
    device = check_device(torch.device(prm['device']))
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    return model, device, prm

def learn(model, train_data, prm):
    device = check_device(torch.device(prm['device']))
    model.train_setup(prm)
    model.to(device)
    optimizer = model.optimizer
    for epoch in range(prm.get('epochs', 1)):
        model.learn(train_data)
        if epoch % 10 == 0:
            print(f'Epoch {epoch}, Loss: {model.criteria[0].loss}')
        if epoch % 20 == 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.9
    return model

def get_model(prm):
    device = check_device(torch.device(prm['device']))
    model, device, prm = train_setup(prm)
    model = learn(model, train_data, prm)
    return model

def get_model_edge(prm):
    device = check_device(torch.device(prm['device']))
    model, device, prm = train_setup(prm)
    model = learn(model, train_data, prm)
    return model

# Generate a random 1x3x32x32 tensor for dummy input
def generate_dummy_input(batch_size, channels, height, width):
    return torch.randn(batch_size, channels, height, width, dtype=torch.float32)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def model_size(model):
    return sum(t.numel() for t in model.parameters()) * 4 / 1024 / 1024

def infer_shape(batch_size):
    return (batch_size, 3, 32, 32)

def validate_shape(inp_shape):
    return inp_shape[1] == 3 and inp_shape[2] == 32 and inp_shape[3] == 32

def train_setup(prm):
    device = check_device(torch.device(prm['device']))
    in_shape = infer_shape(prm['batch_size'])
    assert validate_shape(in_shape)
    model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    return model, device, prm

def get_dataset_edge(dataset_name, prm):
    return dataset_name

def get_data_loader(dataset, prm):
    return dataset

def get_data_loader_edge(dataset_name, prm):
    return get_data_loader(get_dataset_edge(dataset_name, prm), prm)

# The following code is for debugging purposes. It will be removed in the final evaluation script.
if __name__ == '__main__':
    import os
    import torch.nn as nn
    from torchinfo import summary
    prm = {'lr': 0.01, 'momentum': 0.9, 'device': 'cpu', 'epochs': 1, 'dropout': 0.5, 'weight_decay': 0.0005}
    in_shape = (1, 3, 32, 32)
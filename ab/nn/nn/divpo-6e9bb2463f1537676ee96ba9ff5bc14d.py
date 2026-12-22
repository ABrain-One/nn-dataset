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
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(layer_index):
    best_params = None
    best_error = 1.0
    for channels in [16, 24, 32, 48]:
        for out_channels in [32, 64, 128]:
            model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={'lr': 0.01, 'momentum': 0.9}, device='cpu')
            total_params = count_params(model)
            error = (total_params - 500000) / total_params
            if error < best_error:
                best_error = error
                best_params = {'layer_index': layer_index, 'channels': channels, 'out_channels': out_channels}
    return best_params

def exp_channels(layer_index, in_channels):
    prm = {'lr': 0.01, 'momentum': 0.9}
    best_channels = get_best_channels(layer_index)
    if best_channels is None:
        return None
    in_channels = best_channels['channels']
    out_channels = best_channels['out_channels']
    return (in_channels, out_channels, layer_index, prm)

def exp_best_channels(in_channels, layer_index):
    return exp_channels(layer_index, in_channels)

def exp_best_channels_v2(in_channels, layer_index):
    prm = {'lr': 0.01, 'momentum': 0.9}
    best_channels = get_best_channels(layer_index)
    if best_channels is None:
        return None
    in_channels = best_channels['channels']
    out_channels = best_channels['out_channels']
    return (in_channels, out_channels, layer_index, prm)

def get_learning_rate(model):
    return model.optimizer.param_groups[0]['lr']

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.device = device
    model.to(device)
    return model, device, get_learning_rate(model)

def train_dataset(model, dataset, prm):
    device, _ = train_setup(model, prm)
    train_data = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    model.learn(train_data)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}

def final_validate(model, prm, train_dataset):
    device, learning_rate = train_setup(model, prm)
    model = train_dataset(model, train_dataset, prm)
    val_dataset = train_dataset  # Assume train_dataset is already shuffled
    val_data = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_data:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def train_dataset_v2(model, dataset, prm):
    device, learning_rate = train_setup(model, prm)
    train_data = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    model.optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=prm.get('momentum', 0.9)
    )
    model.criteria = nn.CrossEntropyLoss().to(device)
    for epoch in range(1, 21):
        model.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(device), labels.to(device)
            model.optimizer.zero_grad()
            outputs = model(inputs)
            loss = model.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3)
            model.optimizer.step()
        if epoch % 5 == 0:
            val_dataset = train_dataset  # Assume train_dataset is already shuffled
            val_data = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in val_data:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            accuracy = correct / total
            print(f'Epoch {epoch}, Validation Accuracy: {accuracy}')
    return model

def train_dataset_v3(model, dataset, prm):
    device, learning_rate = train_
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
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, out_shape[0])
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def train_setup(model, prm):
    model.train_setup(prm)
    return model

def get_train_data_loader(dataset, prm):
    return torch.utils.data.DataLoader(dataset, batch_size=prm.get('batch_size', 32), shuffle=True)

def train_for_epoch(model, train_data, prm):
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def create_model(in_shape, out_shape, prm):
    device = torch.device('cpu')
    model_size = get_model_size(Net(in_shape, out_shape, prm, device))
    while model_size > 500000:
        prm['dropout'] = prm.get('dropout', 0.5) * 1.1
        model = Net(in_shape, out_shape, prm, device)
        model_size = get_model_size(model)
    prm['dropout'] = prm.get('dropout', 0.5)
    model = Net(in_shape, out_shape, prm, device)
    model = train_setup(model, prm)
    return model

def run_training_loop(dataset, prm):
    prm['batch_size'] = 64
    prm['lr'] = 0.001
    prm['momentum'] = 0.9
    train_data = get_train_data_loader(dataset, prm)
    model = create_model((3, 32, 32), (10,), prm)
    model_size = get_model_size(model)
    print(f"Model size: {model_size} parameters: {count_params(model)}")
    for epoch in range(10):
        train_for_epoch(model, train_data, prm)
        print(f"Epoch {epoch+1}, Loss: {model.criteria.loss}")
    return model

def get_edge_model():
    prm = {'batch_size': 64, 'lr': 0.001, 'momentum': 0.9, 'dropout': 0.5}
    dataset = torch.utils.data.TensorDataset(
        torch.randn(1000, 3, 32, 32),
        torch.randint(0, 10, (1000,), dtype=torch.long)
    )
    model = run_training_loop(dataset, prm)
    return model

def get_optimal_channels(in_shape, layer_bounds, prm):
    channel_bounds = [(3, 32), (32, 32)]
    for layer_limit in layer_bounds:
        channel_bounds.append((channel_bounds[-1][1], min(channel_bounds[-1][1] * 2, layer_limit)))
    return channel_bounds[-1][1]

def optimal_channels(in_shape, layer_bounds):
    prm = {'dropout': 0.5}
    return get_optimal_channels(in_shape, layer_bounds, prm)

def target_resolution(in_shape, layer_bounds):
    channels = optimal_channels(in_shape, layer_bounds)
    return (channels, 32, 32)

def supported_hyperparameters():
    return {'lr', 'momentum', 'dropout'}

def get_model_complexity_info(model, input_size, device):
    input_size = (1, input_size[1], input_size[2], input_size[3])
    flops = torchvision.models.get_model_complexity_info(model, input_size, device)[0]
    params = sum(p.numel() for p in model.parameters())
    return {'flops': flops, 'params': params}

def train_setup(model, prm):
    model.train()
    model.to(device)
    if 'lr' in prm:
        optimizer = torch.optim.SGD(model.parameters(), lr=prm['lr'], momentum=prm.get('momentum', 0.9))
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    model.criteria = nn.CrossEntropyLoss()
    return optimizer

def learn(model, train_data):
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss
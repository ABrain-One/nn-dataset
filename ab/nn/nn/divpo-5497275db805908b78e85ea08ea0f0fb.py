import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.out_features = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 64, kernel_size=3, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.layer1 = self._make_layer(64, 64, 2, 1)
        self.layer2 = self._make_layer(64, 128, 2, 1)
        self.layer3 = self._make_layer(128, 256, 2, 1)
        self.layer4 = self._make_layer(256, 512, 2, 1)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(512 * 6 * 6, self.out_features)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(Block(in_channels, out_channels, stride))
        for i in range(1, blocks):
            layers.append(Block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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
    def __init__(self, in_channels, out_channels, stride=1):
        super(Block, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

def check_shape(prm, x):
    return x

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

baseline_hyperparameters = {'lr': 0.01, 'momentum': 0.9}

def train_val_split(data_obj, prm):
    val_size = 0.2
    random_seed = 42

    dataset_size = len(data_obj)
    indices = list(range(dataset_size))
    split = int(np.floor(val_size * dataset_size))

    np.random.seed(random_seed)
    np.random.shuffle(indices)
    train_indices, val_indices = indices[split:], indices[:split]

    train_sampler = SubsetRandomSampler(train_indices)
    valid_sampler = SubsetRandomSampler(val_indices)

    train_data_obj = torch.utils.data.DataLoader(data_obj, sampler=train_sampler, batch_size=prm['batch_size'])
    valid_data_obj = torch.utils.data.DataLoader(data_obj, sampler=valid_sampler, batch_size=prm['batch_size'])

    return train_data_obj, valid_data_obj

def build_model(prm):
    model = Net(
        in_shape=(3, 32, 32),
        out_shape=(10,),
        prm=prm,
        device=torch.device('cpu')
    )

    assert count_params(model) <= 500000, 'Total parameters should be <= 500000'
    return model

def select_best_model(log):
    key = 'val_acc'
    id_ = max(log, key=lambda x: log[x][key])
    print(f'Best model is {id_} with {key} = {log[id_][key]}')
    return log[id_]['model']

def run(prm, data_obj):
    prm['batch_size'] = 32
    prm['epochs'] = 10

    train_data_obj, valid_data_obj = train_val_split(data_obj, prm)
    model = build_model(prm)

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
        weight_decay=prm.get('weight_decay', 0.0001)
    )

    log = {}
    for epoch in range(prm['epochs']):
        print(f'Epoch {epoch + 1}/{prm["epochs"]}')

        model.train_setup(prm)

        for inputs, labels in train_data_obj:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3)
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in valid_data_obj:
                inputs, labels = inputs.to(model.device), labels.to(model.device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        val_acc = correct / total
        print(f'Validation Accuracy: {val_acc}')

        log[str(model)] = {'val_acc': val_acc, 'model': model}

    best_model = select_best_model(log)
    return best_model
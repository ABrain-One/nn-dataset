import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def prm_filter(prm):
    if 'lr' in prm:
        prm['lr'] = max(prm['lr'], 0.001)
    return prm

def get_unique_name():
    return 'Net_CIFAR10_edge_friendly'

def get_model(in_shape, out_shape, prm):
    prm = prm_filter(prm)
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    model_size = sum(p.numel() for p in model.parameters())
    assert model_size <= 500000, 'Model size exceeds limit.'
    return model, get_unique_name()

# Edge-friendly training setup
def train_setup(model, prm):
    model.train_setup(prm)
    model.optimizer.param_groups[0]['lr'] = max(prm.get('lr', 0.001), 0.001)
    return model

# Dummy dataset for evaluation shape check
class DummyDataset(torch.utils.data.Dataset):
    def __init__(self):
        self.data = torch.rand(100, 3, 32, 32)
        self.labels = torch.randint(0, 10, (100,))

    def __getitem__(self, index):
        return self.data[index], self.labels[index]

    def __len__(self):
        return len(self.data)

# Evaluation function (must be unique)
def eval_model(model, prm, device):
    model = model.to(device)
    dataset = DummyDataset()
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)
    model.learn(data_loader)
    return model

# Dummy test to check for shape consistency
def test_shape_consistency():
    in_shape = (3, 32, 32)
    out_shape = (10,)
    prm = {'lr': 0.001, 'momentum': 0.9, 'weight_decay': 0.0005}
    model, _ = get_model(in_shape, out_shape, prm)
    assert model.in_channels == 3, 'Input channel count is incorrect.'
    assert model.num_classes == 10, 'Output class count is incorrect.'

test_shape_consistency()
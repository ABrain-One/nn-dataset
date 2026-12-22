import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # this is 3 for RGB
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.dropout(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def get_train_batch(data_obj, size):
    data_obj.set_epoch(1)  # for deterministic behavior
    return data_obj.next_train_batch(size)

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    return model, device, lambda: get_train_batch(model.data, 64)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def check_shape(input_shape):
    assert isinstance(input_shape, tuple)
    assert len(input_shape) == 4, 'Expected input_shape to be (batch, channels, height, width) but got incorrect shape.'
    assert input_shape[0] == 1 or input_shape[0] == 3, 'Expected input_shape[0] to be 1 or 3 but got: %s' % input_shape[0]

def get_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    assert len(out_shape) == 2, 'out_shape should be (classes,) or (dataset.n_classes,)'
    assert isinstance(prm, dict), 'prm should be a dictionary containing hyperparameters.'
    assert 'lr' in prm, 'LR not found in hyperparameters'
    assert 'momentum' in prm, 'Momentum not found in hyperparameters'

    # Assign default dropout if not in prm
    prm['dropout'] = prm.get('dropout', 0.2)

    # Verify that dropout is within bounds (0, 1]
    assert prm['dropout'] > 0 and prm['dropout'] <= 1, 'Dropout rate must be in (0, 1]'

    # Define dummy dataset to ensure we can create inputs of correct size
    class DummyDataset:
        def __init__(self):
            self.size = 1000

        def next_train_batch(self, size):
            return torch.randn(size, *in_shape[1:])

        def set_epoch(self, epoch):
            pass

    model = Net(in_shape, out_shape, prm, device='cpu')
    dummy_data = DummyDataset()
    input_size = next(model.parameters()).shape
    total_params = count_params(model)

    assert total_params <= 500000, 'Total parameters exceed limit: %s > %s' % (total_params, 500000)
    assert input_size == in_shape[1:], 'Input size mismatch: %s != %s' % (input_size, in_shape[1:])

    return model, train_setup(prm)
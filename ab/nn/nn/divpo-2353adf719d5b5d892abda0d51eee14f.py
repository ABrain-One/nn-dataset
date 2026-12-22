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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def forward(self, x):
        x = self.conv1(x)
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

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def learn_and_predict(model, dataset, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    optimizer = model.optimizer
    criterion = model.criteria[0]
    model.to(device)

    for inputs, labels in dataset:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3)
        optimizer.step()

    with torch.no_grad():
        for inputs, _ in dataset:
            inputs = inputs.to(device)
            model.forward(inputs)

    predictions = []
    with torch.no_grad():
        for inputs, labels in dataset:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            predictions.extend(predicted.cpu().numpy())
    return predictions

def prm_for_train_setup(lr, momentum):
    return {'lr': lr, 'momentum': momentum, 'weight_decay': 0.0005}

def train_setup(model, lr, momentum):
    prm = prm_for_train_setup(lr, momentum)
    model.train_setup(prm)

def get_model():
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm={}, device=None)
    return model

def check_model(model):
    x = torch.randn(1, 3, 32, 32)
    y = model(x)
    assert y.shape == torch.Size([1, 10]), y.shape
    assert y.device.type == 'cpu', y.device
    assert y.abs().max().item() < 100

def get_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def is_valid_hyperparameter(hyperparam):
    model = get_model()
    for _ in range(10):
        try:
            lr = hyperparam * 0.01
            momentum = hyperparam * 0.9
            train_setup(model, lr, momentum)
            learn_and_predict(model, [torch.randn(1, 3, 32, 32), torch.randint(0, 10, (1,))],
                              prm_for_train_setup(lr, momentum))
            return True
        except Exception as e:
            if "out of memory" in str(e):
                continue
            else:
                return False
    return False

def main():
    hyperparam = 0.2
    model = get_model()
    lr = hyperparam * 0.01
    momentum = hyperparam * 0.9
    train_setup(model, lr, momentum)
    dataset = [torch.randn(1, 3, 32, 32), torch.randint(0, 10, (1,))]
    prm = prm_for_train_setup(lr, momentum)
    learn_and_predict(model, dataset, prm)
    print(f'Successfully trained model with params up to {get_params(model)}')
    print(f'Hyperparameter value: {hyperparam}')
    print(f'Hyperparameter result: {is_valid_hyperparameter(hyperparam)}')

if __name__ == '__main__':
    main()
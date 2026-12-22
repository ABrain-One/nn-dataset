import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # 3 for CIFAR-10
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Input resolution after the first convolution
        x = torch.zeros(1, self.channels, 32, 32, device=self.device)
        with torch.no_grad():
            x = self.conv1(x)
            x = self.maxpool(x)
        return x.shape[-2:]

    def get_output_resolution(self):
        # Output feature map size after the last maxpool
        x = torch.zeros(1, self.channels, 32, 32, device=self.device)
        with torch.no_grad():
            x = self.conv1(x)
            x = self.maxpool(x)
            x = self.avgpool(x)
        return x.shape[-2:]

    def get_output_features(self):
        # Output feature channels from the last maxpool
        return self.conv1.out_channels

    def get_classifier(self):
        return self.classifier

    def to_train_mode(self):
        self.train()

def supported_hyperparameters():
    return {'lr', 'momentum'}

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train_setup(prm)

def get_learning_rate(model):
    return model.optimizer.param_groups[0]['lr']

def get_momentum(model):
    return model.optimizer.param_groups[0]['momentum']

def learn(data_loader):
    model.learn(data_loader)

def count_params(model):
    return model.count_params()

def get_input_resolution(model):
    return model.get_input_resolution()

def get_output_resolution(model):
    return model.get_output_resolution()

def get_output_features(model):
    return model.get_output_features()

def get_classifier(model):
    return model.get_classifier()

def to_train_mode(model):
    return model.to_train_mode()

def evaluate(model, val_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model

def get_best_hyperparameters(train_data, val_data, prm_space, attempt_limit):
    best_acc = 0.0
    best_prm = None
    attempt = 0
    while attempt < attempt_limit and best_acc < 0.85:
        prm = prm_space.sample_dict()
        model = create_model(train_data.dataset.tensors[0].shape, val_data.dataset.tensors[1], prm)
        train_setup(model, prm)
        optimizer = torch.optim.SGD(model.parameters(), lr=get_learning__rate(model), momentum=get_momentum(model))
        for inputs, labels in train_data:
            inputs, labels = inputs.to(model.device), labels.to(model.device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        val_acc = evaluate(model, val_data)
        if val_acc > best_acc:
            best_acc = val_acc
            best_prm = prm
        attempt += 1
    return best_prm

def generate_code(prm):
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=torch.device('cpu'))
    return torch.jit.trace(model, torch.zeros(1, 3, 32, 32))

def main():
    prm = {'lr': 0.01, 'momentum': 0.9}
    in_shape = (3, 32, 32)
    out_shape = (10,)
    train_data = torch.utils.data.DataLoader(torch.randn(100, *in_shape), batch_size=32)
    val_data = torch.utils.data.DataLoader(torch.randn(50, *in_shape), batch_size=32)
    prm_space = torch.optim.lr_scheduler.ConstantLR(torch.optim.SGD(torch.nn.Linear(1, 1), lr=0.01), 1)
    attempt_limit = 5
    best_prm = get_best_hyperparameters(train_data, val_data, prm_space, attempt_limit)
    model = create_model(in_shape, out_shape, best_prm)
    model.to('cpu')
    model.train()
    for inputs, labels in train_data:
        model.learn((inputs, labels))
    code = generate_code(best_prm)
    print(code)

if __name__ == '__main__':
    main()
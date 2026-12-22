import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.block(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        dropout = prm.get('dropout', 0.2)
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            Block(16, 16),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(16, 32, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 128, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(128*6*6, num_classes)

    def forward(self, x):
        x = self.features(x)
        B = x.shape[0]
        x = x.view(B, -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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

class supported_hyperparameters():
    def __init__(self):
        self.hparam_list = ['lr', 'momentum']

    def __contains__(self, item):
        return item in self.hparam_list

class TrainWrapper():
    def __init__(self, model, prm):
        self.model = model
        self.device = 'cpu'
        self.prm = prm
        self.optimizer = None
        self.loss_func = torch.nn.CrossEntropyLoss()

    def setup(self):
        self.model.train_setup(self.prm)
        self.optimizer = self.model.optimizer
        self.model.to(self.device)

    def learn(self, train_dataset):
        self.model.learn(train_dataset)

    def learn_once(self, train_dataset):
        self.setup()
        self.model.features.train()
        epoch_loss = 0.0
        epoch_acc = 0.0
        data_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=100, shuffle=False)
        for inputs, labels in data_loader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.loss_func(outputs, labels)
            loss.backward()
            epoch_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            correct = (predicted == labels).sum().item()
            epoch_acc += correct
            self.optimizer.step()
        return epoch_loss / len(train_dataset), epoch_acc / len(train_dataset)


def validate(model, device, val_loader, criterion):
    model.eval()  # Set model to evaluation mode
    total_loss = 0.0
    total_correct = 0
    with torch.no_grad():  # Disable gradient tracking for validation
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item() * target.size(0)
            pred = output.argmax(dim=1, keepdim=True)
            total_correct += pred.eq(target.view_as(pred)).sum().item()
    avg_loss = total_loss / len(val_loader.dataset)
    avg_acc = total_correct / len(val_loader.dataset)
    return avg_acc, avg_loss

def train_model(model, train_dataset, val_dataset, learning_rate, momentum, epochs, device):
    prm = {'lr': learning_rate, 'momentum': momentum}
    wrapper = TrainWrapper(model, prm)
    criterion = torch.nn.CrossEntropyLoss()
    best_accuracy = 0.0

    for epoch in range(epochs):
        print(f'Training epoch {epoch + 1}/{epochs}')
        train_loss, train_accuracy = wrapper.learn_once(train_dataset)
        print(f'Training loss: {train_loss}, Training accuracy: {train_accuracy}')

        print(f'Validating epoch {epoch + 1}/{epochs}')
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)
        val_accuracy, val_loss = validate(model, device, val_loader, criterion)
        print(f'Validation accuracy: {val_accuracy}, Validation loss: {val_loss}')

        # Optional: save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), 'best_model.pth')
    print(f'Best validation accuracy: {best_accuracy}')
    return best_accuracy
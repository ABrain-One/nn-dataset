import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

def get_channels_out(channels_in, kernel_size, stride=1, padding=0, dilation=1, groups=1):
    out_size = (channels_in * kernel_size * kernel_size * 2 * groups) // (dilation * dilation)
    return (out_size + 1) // 2

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        channels_in = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        in_channels = channels_in
        self._channels_out_7x7 = get_channels_out(in_channels, 7, 2, 3)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, self._channels_out_7x7, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(self._channels_out_7x7),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Dropout(p=0.2),
            nn.Conv2d(self._channels_out_7x7, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Dropout(p=0.2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveMaxPool2d((6, 6)),
            nn.Dropout(p=0.2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (6, 6))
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def evaluate(self, data_loader):
        self.eval()
        correct, total, loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for inputs, labels in data_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                loss_sum += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        return correct / total, loss_sum / total

def run_training(config):
    prm = config['hyperparameters']
    in_shape = config['input_shape']
    out_shape = config['output_shape']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    train_data = torch.utils.data.DataLoader(CIFAR10(root='./data', train=True, download=True, transform=ToTensor()), batch_size=prm.get('batch_size', 32), shuffle=True)
    model.learn(train_data)
    return model
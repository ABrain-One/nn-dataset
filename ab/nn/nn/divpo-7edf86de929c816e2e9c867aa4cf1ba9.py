import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            Block(in_channels, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(512, 512, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

        self.to_parameters = lambda: self.parameters()

    def forward(self, x):
        x = self.stem(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        lr = prm.get('lr', 0.01)
        momentum = prm.get('momentum', 0.9)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=0.0001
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_shape(x):
    assert x.dim() == 4, 'expected 4D tensor (batch x channels x height x width), but got' + str(x.dim()) + 'D tensor instead'
    assert x.shape[1] in [1, 3], 'expected channels-first 1ch/3ch image tensor, but got' + str(x.shape[1]) + ' channels instead'

def train_pipeline(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train_setup(prm)
    optimizer = model.optimizer
    criterion = model.criteria[0]

    for epoch in range(prm['epochs']):
        model.learn(train_data)

        model.eval()
        total_loss, total_accuracy = 0, 0
        with torch.no_grad():
            for inputs, labels in valid_data:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * labels.size(0)
                accuracy = (outputs.argmax(1) == labels).sum().item()
                total_accuracy += accuracy

        avg_loss = total_loss / len(train_data.dataset)
        avg_accuracy = total_accuracy / len(valid_data.dataset)
        print(f'Epoch {epoch+1}, Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.4f}')

        if epoch % 10 == 0:
            torch.save(model.state_dict(), 'model_epoch_{}.pth'.format(epoch+1))

def create_model(in_shape, out_shape, prm):
    check_shape(in_shape)
    class_count = out_shape[0]
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    assert model.count_params() <= 500000, 'Total parameter count should be less than or equal to 500000'
    return model
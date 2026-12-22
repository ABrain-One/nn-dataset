import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]

        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.layer1 = self._make_layer(32, 32, 3, 1, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2, 1)
        self.layer3 = self._make_layer(64, 128, 3, 2, 1)

        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        self._initialize_weights()

        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout = prm.get('dropout', 0.3)

    def _make_layer(self, in_channels, out_channels, blocks, stride, dilate):
        layers = []
        layers.append(Block(in_channels, out_channels, kernel_size=3, stride=stride, padding=dilate, dilation=dilate, groups=1, bias=False))
        for _ in range(blocks):
            layers.append(Block(out_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=False))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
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

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

SIZE = 32
EPOCHS = 1

# Synthetic data for training and evaluation
class SyntheticDataset(torch.utils.data.Dataset):
    def __init__(self, size, imgs, labels):
        self.size = size
        self.imgs = imgs
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.imgs[idx]
        img = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        return img.float() / 255, self.labels[idx]

class NetEvaluator:
    def __init__(self, net):
        self.net = net

    def setup(self, prm):
        self.device = torch.device('cpu')
        self.net.train_setup(prm)

    def predict(self, batch):
        with torch.no_grad():
            self.net.eval()
            outputs = self.net(batch)
            _, predicted = torch.max(outputs.data, 1)
            return predicted

    def learn(self, train_data):
        self.net.learn(train_data)

def train(net, train_data, device):
    evaluator = NetEvaluator(net)
    prm = {'lr': 0.01, 'momentum': 0.9, 'weight_decay': 0.0005}
    evaluator.setup(prm)

    for epoch in range(EPOCHS):
        running_loss = 0.0
        for inputs, labels in train_data:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = net(inputs)
            loss = nn.CrossEntropyLoss()(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            optimizer = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
            optimizer.step()
            running_loss += loss.item()
        print(f'Epoch {epoch + 1}, Loss: {running_loss / len(train_data)}')

    print('Finished Training')

def generate_synthetic_data(num_samples, num_classes):
    imgs = np.random.rand(num_samples, SIZE, SIZE, 3) * 255
    labels = np.random.randint(0, num_classes, num_samples)
    return imgs, labels

def make_even(num):
    return num + num % 2

def calculate_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def create_synthetic_data(num_samples, size, num_classes):
    imgs, labels = generate_synthetic_data(num_samples, num_classes)
    return SyntheticDataset(size, imgs, labels)

def create_dataloader(dataset, batch_size):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

def train_loop(model, dataloader, device):
    model.train()
    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to
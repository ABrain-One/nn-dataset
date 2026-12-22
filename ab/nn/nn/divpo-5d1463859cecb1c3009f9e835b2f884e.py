import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return nn.functional.relu(self.block(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        # Use prm.get('dropout', 0.0) or prm.get('weight_decay', 0.0) ONLY if you also list them in supported_hyperparameters
        self.blocks = nn.Sequential(
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128),
            nn.MaxPool2d(2, 2),
            Block(128, 256),
            nn.MaxPool2d(2, 2),
            Block(256, 512),
            nn.MaxPool2d(2, 2),
            Block(512, 512)
        )
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = nn.functional.adaptive_avg_pool2d(x, 1)
        x = x.view(x.size(0), -1)
        return self.fc(x)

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

# Include your hyperparameters here:
class Test_Config:
    def __init__(self, lr=0.01, momentum=0.9):
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = 0.0005
        self.size_train = 256
        self.random_resized_crop = 0.0
        self.size_test = 256
        self.flip_vert_train = 0.0
        self.color_jitter = 0.0
        self.brightness = 0.0
        self.contrast = 0.0
        self.random_grayscale = 0.0
        self.equalize = 0.0
        self.sharpen = 0.0
        self.blur = 0.0
        self.dropout = 0.1
        self.batch_size = 16
        self.num_workers = 0
        self.epochs = 1
        self.optimizer = 'sgd'
        self.dataset = 'cifar10'
        self.device = 'cpu'
        self.prm = None

def train_setup(model, prm):
    config = Test_Config(prm)
    model.train_setup(config.prm)
    return model

def get_vocabulary():
    return ['a', 'b', 'c', 'd', 'e']

class DataProcessor:
    def __init__(self, prm):
        self.prm = prm
        self.vocabulary = get_vocabulary()

    def _get_word(self, id):
        return self.vocabulary[id]

    def process(self, data):
        res = []
        for id, l in data:
            word = self._get_word(id)
            res.append((word, l, int(l[1]) != 0))
        return res

def test_DataProcessor():
    prm = {'a': 1, 'b': 2}
    dp = DataProcessor(prm)
    data = [(0, [1, 0]), (1, [0, 1])]
    assert dp.process(data) == [('a', [1, 0], True), ('b', [0, 1], False)]

class WordModel(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.embedding_dim = 2
        self.num_classes = int(out_shape[0])

        self.embedding = nn.Embedding(len(get_vocabulary()), self.embedding_dim)
        self.classifier = nn.Linear(self.embedding_dim, self.num_classes)
        self.dp = DataProcessor(prm)

    def forward(self, x):
        return self.classifier(self.embedding(x))

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))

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
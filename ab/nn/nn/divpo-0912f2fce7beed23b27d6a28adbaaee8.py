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
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )
        self.block1 = Block(64, 64)
        self.block2 = Block(64, 128)
        self.block3 = Block(128, 256)
        self.block4 = Block(256, 512)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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

def check_accuracy(loader, model):
    num_correct = 0
    num_samples = 0
    model.eval()

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            scores = model(x)
            _, preds = scores.max(1)
            num_correct += (preds == y).sum()
            num_samples += preds.size(0)

    model.train()
    return num_correct.float() / num_samples

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class TestNet(Net):
    def __init__(self, in_shape, out_shape, prm):
        super(TestNet, self).__init__(in_shape, out_shape, prm, device)

    def learn(self, train_data):
        return super(TestNet, self).learn(train_data)

    def train_setup(self, prm):
        super(TestNet, self).train_setup(prm)

    def get_loss(self, x, y):
        return self.criteria[0](self(x), y)

def get_model(in_shape, out_shape, prm):
    model = TestNet(in_shape, out_shape, prm)
    assert count_parameters(model) <= 500000
    return model

def get_dataset(prm):
    import torchvision.datasets as dset
    dataset_root = './data'
    train_dataset = dset.CIFAR10(root=dataset_root, train=True, download=True)
    return train_dataset, dset.CIFAR10(root=dataset_root, train=False, download=True)


def train_dataset(prm):
    import torchvision.transforms as T
    trans = T.Compose([
        T.RandomResizedCrop(224),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = get_dataset(prm)
    return trans(dataset)

def train_loader(prm):
    dataset = train_dataset(prm)
    return torch.utils.data.DataLoader(dataset, batch_size=prm['batch_size'], shuffle=True)

def val_loader(prm):
    dataset = get_dataset(prm)
    return torch.utils.data.DataLoader(dataset, batch_size=prm['batch_size'])

def test_dataset(prm):
    import torchvision.transforms as T
    trans = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    dataset = get_dataset(prm)
    return trans(dataset)

def test_loader(prm):
    dataset = test_dataset(prm)
    return torch.utils.data.DataLoader(dataset, batch_size=prm['batch_size'])

class Model(nn.Module):
    def __init__(self, in_shape, out_shape, prm):
        super(Model, self).__init__()
        self.model = get_model(in_shape, out_shape, prm)

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
        self.model.train_setup(prm)

    def learn(self, train_data):
        return self.model.learn(train_data)

    def get_loss(self, x, y):
        return self.model.get_loss(x, y)

    def check_accuracy(self, loader):
        return self.model.check_accuracy(loader, self.model)

    def parameters(self):
        return self.model.parameters()

    def get_lr(self, prm):
        return prm.get('lr', 0.01)

    def configure_optimizers(self, prm):
        lr = self.get_lr(prm)
        return torch.optim.SGD(self.parameters(), lr=lr, momentum=0.9)

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = self.get_loss(x, y)
        return {'loss': loss}

    def validation_step(self, batch, batch_idx):
        x, y = batch
        loss = self.get_loss(x, y)
        return {'val_loss': loss}

    def validation_epoch_end(self, outputs):
        avg_loss = torch
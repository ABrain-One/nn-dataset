import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            residual = self.downsample(x)
        out += residual
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

    def build_features(self):
        layers = []
        layers.append(nn.Conv2d(self.in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False))
        layers.append(nn.BatchNorm2d(64))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        layers.append(ResidualBlock(64, 64))
        layers.append(ResidualBlock(64, 64))

        layers.append(nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(128))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

        layers.append(ResidualBlock(128, 128))
        layers.append(ResidualBlock(128, 128))

        self._last_channels = 128
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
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

# Provide an example configuration for training_args
training_args = {
    "learning_rate": 2e-3,
    "per_device_train_batch_size": 32,
    "num_train_epochs": 3,
    "weight_decay": 0.01,
    "warmup_steps": 500,
    "logging_dir": "./logs",
    "logging_steps": 10,
    "output_dir": "./results",
}

# Define a dummy tokenizer for compatibility
class DummyTokenizer:
    def __init__(self, vocab_size=20000, unk_token="<unk>", bos_token="<s>", eos_token="</s>"):
        self.vocab_size = vocab_size
        self.unk_token = unk_token
        self.bos_token = bos_token
        self.eos_token = eos_token

    def __call__(self, text, *args, **kwargs):
        return {"input_ids": torch.tensor([[1, 2, 3]])}, None

    def __len__(self):
        return self.vocab_size

    def __getitem__(self, item):
        return item

    def add_special_tokens(self, special_tokens_dict):
        return self

    def add_tokens(self, new_tokens):
        return self

    def convert_tokens_to_ids(self, tokens):
        return [self.bos_token_id, self.eos_token_id]

    @property
    def bos_token_id(self):
        return 1

    @property
    def eos_token_id(self):
        return 2

    @property
    def unk_token_id(self):
        return 3

# This dummy tokenizer is used for compatibility and will not be used during the model training
dummy_tokenizer = DummyTokenizer()

def configuration():
    prm = {
        'lr': 2e-3,
        'momentum': 0.9,
    }
    return prm

def check_shape_and_dtype(x):
    assert x.shape[0] == 3, 'Expected batch dimension to be 3 but got shape {}'.format(x.shape)
    assert x.dtype == torch.float32, 'Expected dtype to be torch.float32 but got {}'.format(x.dtype)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def learn(net, train_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net, device = train_setup(net, prm)
    net.learn(train_data)
    return net

def supported_hyperparameters():
    return {'lr', 'momentum'}

def prm_sanity_check(prm):
    for hp in prm:
        assert hp in supported_hyperparameters(), 'Invalid hyperparameter: {}'.format(hp)

def get_train_dataset(data_path, prm):
    prm_sanity_check(prm)
    import torchvision.transforms as transforms
    import torchvision.datasets as datasets
    
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([
        transforms.RandomResizedCrop(size=224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ])
    
    train_dataset = datasets.ImageFolder(root=data_path, transform=transform)
    return train_dataset

def get_train_dataloader(data_path, prm):
    prm_sanity_check(prm)
    train_dataset = get_train_dataset(data_path, prm)
    
    batch_
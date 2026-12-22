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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_loss_and_metrics(self):
        return nn.CrossEntropyLoss(), {'acc': nn.metrics.Accuracy()}

def get_train_transform():
    return nn.Sequential(
        nn.RandomResizedCrop(size=32, scale=(0.8, 1.0)),
        nn.RandomHorizontalFlip(),
        nn.RandomGrayscale(p=0.2),
        nn.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        nn.ToTensor(),
        nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
    )

def get_val_transform():
    return nn.Sequential(
        nn.Resize(size=32),
        nn.ToTensor(),
        nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616])
    )

def check_shape(prm):
    return 'in_shape' in prm and isinstance(prm['in_shape'], (list, tuple)) and len(prm['in_shape']) in {3, 4}

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def get_dropout(prm):
    return prm.get('dropout', 0.2)

def train_setup(model, prm):
    device = torch.device('cpu')
    if torch.cuda.is_available():
        device = torch.device('cuda')
    model.train_setup(prm)
    model.to(device)
    return model, device

def learn(model, train_data, prm):
    model.learn(train_data)

def get_model(prm):
    in_shape = prm['in_shape']
    out_shape = prm['out_shape']
    dropout = prm.get('dropout', 0.2)
    model = Net(in_shape, out_shape, prm, device='cpu')
    model.to_shim(dropout=dropout)
    return model

def get_dataset(prm):
    prm['batch_size'] = 32
    prm['num_workers'] = 2
    prm['transform'] = get_train_transform()
    return torch.vision.datasets.CIFAR10(root='./data', train=True, download=True, **prm)

def get_val_dataset(prm):
    prm['batch_size'] = 32
    prm['num_workers'] = 2
    prm['transform'] = get_val_transform()
    return torch.vision.datasets.CIFAR10(root='./data', train=False, download=True, **prm)

def get_dataloader(dataset, prm):
    return torch.utils.data.DataLoader(dataset, shuffle=True, **prm)

def get_optimizer(model, prm):
    lr = get_learning_rate(prm)
    momentum = get_momentum(prm)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    return optimizer

def get_criterion():
    return nn.CrossEntropyLoss()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_model_size():
    return count_params(Net(in_shape=(3, 32, 32), out_shape=(10,), prm={}, device='cpu'))

def get_max_grad_norm(prm):
    return prm.get('grad_norm', 1.0)

def get_scheduler(optimizer, prm):
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.9)

def get_batch_size(prm):
    return prm.get('batch_size', 32)

def get_num_workers(prm):
    return prm.get('num_workers', 2)

def get_image_size(prm):
    return prm.get('image_size', 32)

def get_patch_size(prm):
    return prm.get('patch_size', 8)

def get_num_classes(prm):
    return prm.get('num_classes', 10)

def get_input_channels(prm):
    return prm.get('input_channels', 3)

def get_embedding_dim(prm):
    return prm.get('embedding_dim', 64)

def get_num_heads(prm):
    return prm.get('num_heads', 8)

def get_num_layers(prm):
    return prm.get('num_layers', 2)

def get_dropout(prm):
    return prm.get('dropout', 0.1)

def get_attention_dropout(prm):
    return prm.get('attention_dropout', 0.1)

def get_ffn_dim(prm):
    return prm.get('ffn_dim', 2048)

def get_norm_layer(prm):
    return prm.get('norm_layer', nn.LayerNorm)
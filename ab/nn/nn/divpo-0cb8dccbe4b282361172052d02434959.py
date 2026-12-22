import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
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
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_train_shapes(prm, device):
    return None

def get_optimal_lr(prm):
    return prm['lr'] if 'lr' in prm else 0.01

def train_setup(net, prm):
    lr = get_optimal_lr(prm)
    net.train_setup(prm)
    return net, prm

def get_input_channel_count(in_shape):
    return in_shape[1] if len(in_shape) == 4 else 3

def get_hyperparameters(prm):
    return {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}

def get_dropout_prob(prm):
    return prm.get('dropout', 0.2)

def get_next_hyperparameter(prm):
    for hp in supported_hyperparameters():
        if hp not in prm:
            return hp
    return None

def design_model(in_shape, out_shape, prm):
    prm = {k: prm[k] for k in sorted(prm)}  # ensure consistent order
    in_channels = get_input_channel_count(in_shape)
    target_params = 500000  # target number of trainable params
    dropout = get_dropout_prob(prm)
    net_params = 0
    best_loss = float('inf')
    best_config = None

    for channels in [16, 32, 48]:
        for depth in [4, 5, 6]:
            for use_se in [False, True]:
                class_count = out_shape[0]
                hyperparams = {
                    'lr': 0.01,
                    'momentum': 0.9,
                    'dropout': dropout
                }

                if use_se:
                    channels *= 2  # SE layers add overhead

                next_hp = get_next_hyperparameter(hyperparams)
                if next_hp:
                    hyperparams[next_hp] = prm.get(next_hp, None)

                model_config = {
                    'in_channels': in_channels,
                    'out_channels': channels,
                    'num_blocks': depth,
                    'use_se': use_se,
                    'num_classes': class_count,
                    'hyperparams': hyperparams
                }

                if use_se:
                    model_config['se_channels'] = channels // 2  # for SE blocks

                net_config = Net(in_shape, out_shape, model_config['hyperparams'], device=torch.device('cpu'))
                net_params = net_config.count_params()

                if net_params <= target_params and net_params > net_params:
                    in_channels = channels
                    best_config = model_config
                    best_loss = float('inf')

    if best_config is None:
        channels = int(in_channels * (32. / 3))
        depth = 3
        use_se = False
        class_count = out_shape[0]
        hyperparams = {
            'lr': 0.01,
            'momentum': 0.9,
            'dropout': dropout
        }

        next_hp = get_next_hyperparameter(hyperparams)
        if next_hp:
            hyperparams[next_hp] = prm.get(next_hp, None)

        model_config = {
            'in_channels': in_channels,
            'out_channels': channels,
            'num_blocks': depth,
            'use_se': use_se,
            'num_classes': class_count,
            'hyperparams': hyperparams
        }

        net_config = Net(in_shape, out_shape, model_config['hyperparams'], device=torch.device('cpu'))
        net_params = net_config.count_params()

        if net_params <= target_params and net_params > net_params:
            best_config = model_config

    if best_config is not None:
        return train_setup(Net(in_shape, out_shape, best_config['hyperparams'], device=torch.device('cpu')), prm)
    else:
        return None
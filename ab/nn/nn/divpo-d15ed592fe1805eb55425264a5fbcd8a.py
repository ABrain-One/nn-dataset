import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.in_size = (32, 32)  # patchsize
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=prm.get('weight_decay', 0.0005),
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

def select_hyperparameters(prm):
    # Optimize learning rate and momentum within the given range
    lr = prm['lr'] if 'lr' in prm else 0.05
    momentum = prm['momentum'] if 'momentum' in prm else 0.85
    return {'lr': lr, 'momentum': momentum}

def adjust_prm_for_shape(prm, in_shape, out_shape):
    # Ensure we pass the correct in_channels for CIFAR-10
    prm['in_channels'] = in_shape[1] if len(in_shape) == 4 else 3
    return prm

def get_trainable_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)

def train_setup(net, prm):
    prm = adjust_prm_for_shape(prm, net.in_shape, net.out_shape)
    prm.update(select_hyperparameters(prm))
    net.train_setup(prm)
    return get_trainable_params(net) <= 500000

def invariant_eval_shape():
    return (3, 32, 32)  # channels-first (C, H, W)

def invariant_test_transforms():
    # Keep these transforms invariant for evaluation
    return nn.Sequential(
        nn.Pad(padding=2, padding_mode='reflect'),
        nn.AutoAugment(policy=nn.AutoAugmentPolicy.CIFAR10),
        nn.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.247, 0.243, 0.261]),
    )

def evaluate_model(net, prm, device):
    in_shape = invariant_eval_shape()
    out_shape = torch.rand(2, dtype=torch.long).to(device)  # dummy class token
    prm = {'lr': 0.01, 'momentum': 0.9, **prm}  # final training setup
    net = Net(in_shape, out_shape, prm, device).to(device)
    prm = adjust_prm_for_shape(prm, in_shape, out_shape)
    prm = select_hyperparameters(prm)
    train_data = [(torch.rand(1, *in_shape), torch.randint(0, 10, (1,))) for _ in range(32)]
    net.eval()
    invariant_test_transforms().to(device)
    return net, prm, 0.1  # target_accuracy
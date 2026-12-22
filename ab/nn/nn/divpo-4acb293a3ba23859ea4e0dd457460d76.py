import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(dataset):
    return (3, 32, 32)  # (C, H, W) channels-first for CIFAR-10

def supported_hyperparameters():
    return {'lr', 'momentum', 'weight_decay'}

def get_optimal_hyperparameters(prm):
    return {'lr': 0.01, 'momentum': 0.9, **({} if 'weight_decay' not in prm else {'weight_decay': 0.0005})}

def count_params(net):
    return net.count_params()

def get_loss_function():
    return nn.CrossEntropyLoss()

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_regularization_strength(prm):
    return prm.get('weight_decay', 0.0)

def get_dropout_rate(prm):
    return prm.get('dropout', 0.2)

def get_model_size(net):
    return sum(p.numel() for p in net.parameters())

def is_static_shape():
    return True

def is_spatial_1D():
    return False

def get_kernel_size():
    return 3

def get_depth_multiplier(multiplier):
    return int(multiplier * 1.0)

def get_projection_channels(channels):
    return int(channels * 1.0)

def get_resolution(resolution):
    return int(resolution * 1.0)

def get_num_heads(num_heads):
    return int(num_heads * 1.0)

def get_pooling_kernel_size():
    return (3, 3)

def get_downsample_kernel_size():
    return (3, 3)

def get_num_stages():
    return 3

def get_stage_out_channels(stage_in_channels):
    return int(stage_in_channels * 1.5)

def get_stage_stride(stage_idx):
    return (2 if stage_idx == 0 else 1)

def get_stage_kernel_size(stage_idx):
    return (3, 3)

def get_stage_padding():
    return (1, 1)

def get_final_kernel_size():
    return (3, 3)

def get_first_kernel_size():
    return 3

def get_hyperparameters(dataset):
    in_shape = get_input_shape(dataset)
    prm = {
        'lr': get_learning_rate({'lr': 0.01}),
        'momentum': get_learning_rate({'momentum': 0.9}),
        'weight_decay': get_regularization_strength({'weight_decay': 0.0005}),
        'dropout': get_dropout_rate({'dropout': 0.2})
    }
    return prm, get_optimal_hyperparameters(prm)
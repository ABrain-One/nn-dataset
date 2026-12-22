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
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def from_pretrained(self, pretrained_weight_path):
        if pretrained_weight_path:
            self.load_state_dict(torch.load(pretrained_weight_path, map_location='cpu'))
        else:
            raise ValueError("Provided path is empty. Please provide a valid path to the pretrained model weights.")

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

    def get_momentum(self, prm):
        return prm.get('momentum', 0.9)

    def get_weight_decay(self, prm):
        return prm.get('weight_decay', 0.0)

    def get_dropout(self, prm):
        return prm.get('dropout', 0.2)

    def get_input_resolution(self):
        return 32

    def get_num_classes(self):
        return self.classifier[-1].out_features

    def get_hyperparameters(self):
        return {'lr': self.get_learning_rate(None),
                'momentum': self.get_momentum(None),
                'weight_decay': self.get_weight_decay(None),
                'dropout': self.get_dropout(None)}

    def get_hyperparameters_with_range(self):
        return {'lr': [0.001, 0.01],
                'momentum': [0.8, 0.999],
                'weight_decay': [0.0001, 0.01],
                'dropout': [0.0, 0.5]}

    def get_best_hyperparameters(self, prm):
        lr = self.get_learning_rate(prm)
        momentum = self.get_momentum(prm)
        weight_decay = self.get_weight_decay(prm)
        dropout = self.get_dropout(prm)
        return {'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay, 'dropout': dropout}

    def get_best_hyperparameters_with_range(self, prm):
        lr = self.get_learning_rate(prm)
        momentum = self.get_momentum(prm)
        weight_decay = self.get_weight_decay(prm)
        dropout = self.get_dropout(prm)
        return {'lr': [lr * 0.8, lr * 1.2],
                'momentum': [momentum * 0.8, momentum * 1.2],
                'weight_decay': [weight_decay * 0.8, weight_decay * 1.2],
                'dropout': [dropout * 0.8, dropout * 1.2]}

    def get_best_hyperparameters_with_default(self, prm):
        lr = self.get_learning_rate(prm)
        momentum = self.get_momentum(prm)
        weight_decay = self.get_weight_decay(prm)
        dropout = self.get_dropout(prm)
        return {'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay, 'dropout': dropout}

    def get_best_hyperparameters_with_default_and_range(self, prm):
        lr = self.get_learning_rate(prm)
        momentum = self.get_momentum(prm)
        weight_decay = self.get_weight_decay(prm)
        dropout = self.get_dropout(prm)
        return {'lr': [lr * 0.8, lr * 1.2],
                'momentum': [momentum * 0.8, momentum * 1.2],
                'weight_decay': [weight_decay * 0.8, weight_decay * 1.2],
                'dropout': [dropout * 0.8, dropout * 1.2]}

    def get_best_hyperparameters_with_default_and_strict_range(self, prm):
        lr = self.get_learning_rate(prm)
        momentum = self.get_momentum(prm)
        weight_decay = self.get_weight_decay(prm)
        dropout = self.get_dropout(prm)
        return {'lr': [lr, lr],
                'momentum': [momentum, momentum],
                'weight_decay': [weight_decay, weight_decay],
                'dropout': [dropout, dropout]}

    def get_best_hyperparameters_with_strict_range(self, prm):
        lr = self.get_learning_rate(prm)
        momentum = self.get_momentum(prm)
        weight_decay = self.get_weight_decay(prm)
        dropout = self.get_dropout(prm)
        return {'lr': [lr, lr],
                'momentum': [momentum, momentum],
                'weight_decay': [weight_decay, weight_decay],
                'dropout': [dropout, dropout]}

    def get_best_hyperparameters_with_strict_range_and_default(self, prm):
        lr = self.get_learning_rate(prm)
        momentum = self.get_momentum(prm)
        weight_decay = self.get_weight_decay(prm)
        dropout = self.get_dropout(prm)
        return {'lr': [lr, lr],
                'momentum': [momentum, momentum],
                'weight_decay': [weight_decay, weight_decay],
                'dropout': [dropout, dropout]}

    def get_best_hyperparameters_with_strict_range_and_default_and_range(self, prm):
        lr
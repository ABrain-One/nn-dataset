import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.downsample(residual)
        out = self.relu(out)

        return out

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.image_size = in_shape[2]
        self.num_classes = out_shape[0]
        self.learning_rate = prm['lr']
        self.momentum = prm['momentum']
        self.dropout = prm.get('dropout', 0.5)

        self.features = self.build_features()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(self._last_channels, self.num_classes)

        self.total_params = sum(p.numel() for p in self.parameters())
        self._last_channels = -1

    def build_features(self):
        channels = [32, 64, 128, 256]
        layers = []
        layers.append(
            nn.Conv2d(self.in_channels, channels[0], kernel_size=3, stride=1, padding=1)
        )
        layers.append(nn.BatchNorm2d(channels[0]))
        layers.append(nn.ReLU(inplace=True))

        in_channels = channels[0]
        for out_channels in channels[1:]:
            layers.append(ResBlock(in_channels, out_channels, stride=2))
            in_channels = out_channels

        self._last_channels = channels[-1]
        self.channels = channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
            weight_decay=0.0005
        )
        self.criterion = nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()

    def __repr__(self):
        return f'CIFAR10ResNet(num_classes={self.num_classes}, ' \
               f'channels={self.channels}, ' \
               f'params={self.total_params})'
    def __str__(self) -> str:
        return self.__repr__()
    def __len__(self) -> int:
        return self.total_params

    def get_dropout_prob(self):
        return self.dropout

    def get_num_classes(self):
        return self.num_classes

    def get_input_dim(self):
        return self.in_channels

    def get_hidden_dim(self):
        return self._last_channels

    def get_out_dim(self):
        return self.num_classes

    def get_total_params(self):
        return self.total_params

    def get_device(self):
        return self.device

    def get_learning_rate(self):
        return self.learning_rate

    def get_momentum(self):
        return self.momentum

    def get_weight_decay(self):
        return 0.0005

    def get_train_size(self):
        return len(self.train_data)

    def get_eval_size(self):
        return len(self.eval_data)

    def get_epochs(self):
        return self.epochs

    def get_train_data(self):
        return self.train_data

    def get_eval_data(self):
        return self.eval_data

    def get_transform(self):
        return self.transform

    def get_hyperparameters(self):
        return self.prm

    def get_dataset(self):
        return self.dataset

    def get_target(self):
        return self.target

    def get_results(self):
        return self.results

    def get_schedule(self):
        return self.schedule

    def get_model_path(self):
        return self.model_path

    def get_dataset_path(self):
        return self.dataset_path

    def get_result_path(self):
        return self.result_path

    def get_data_path(self):
        return self.data_path

    def get_param_groups(self):
        return self.param_groups

    def get_lr_scheduler(self):
        return self.lr_scheduler

    def get_optimizer(self):
        return self.optimizer

    def get_criterion(self):
        return self.criterion

    def get_device(self):
        return self.device

    def get_learning_rate(self):
        return self.learning_rate

    def get_momentum(self):
        return self.momentum

    def get_weight_decay(self):
        return 0.0005

    def get_dropout_prob(self):
        return self.dropout

    def get_num_classes(self):
        return self.num_classes

    def get_input_dim(self):
        return self.in_channels

    def get_hidden_dim(self):
        return self._last_channels

    def get_out_dim(self):
        return self.num_classes

    def get_total_params(self):
        return self.total_params

    def get_device(self):
        return self.device

    def get_learning_rate(self):
        return self.learning_rate

    def get_momentum(self):
        return self.momentum

    def get_weight_decay(self):
        return 0.0005

    def get_dropout_prob(self):
        return self.dropout

    def get_num_classes(self):
        return self.num_classes

    def get_input_dim(self):
        return self.in_channels

    def get_hidden_dim(self):
        return self._last_channels

    def get_out_dim(self):
        return self.num_classes
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from input shape
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.Linear(32 * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def from_block(self, block):
        self.conv1 = block.get_first_conv()
        self.bn1 = block.get_first_bn()
        self.in_channels = self.conv1.out_channels
        self._build()
        self._init_weights()

    def _build(self):
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Sequential(
            nn.Linear(self.in_channels * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.num_classes)
        )

    def _init_weights(self):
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

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

    def get_momentum(self, prm):
        return prm.get('momentum', 0.9)

    def get_weight_decay(self, prm):
        return prm.get('weight_decay', 0.0)

    def get_dropout(self, prm):
        return prm.get('dropout', 0.2)

    def get_input_resolution(self):
        return (32, 32)

    def get_num_classes(self):
        return self.num_classes

    def get_channels(self):
        return self.in_channels

    def to_device(self, device):
        self.to(device)
        self.device = device

    def get_loss_fn(self):
        return nn.CrossEntropyLoss()

    def get_optimizer(self, prm):
        lr = self.get_learning_rate(prm)
        momentum = self.get_momentum(prm)
        weight_decay = self.get_weight_decay(prm)
        return torch.optim.SGD(self.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

    def profile(self, input_size):
        input_ = torch.randn(*input_size).to(self.device)
        self.eval()
        return torch.nn.utils.prune.compute_mask(self.conv1, torch.tensor(0.5))

    def _create_auxiliary_head(self, in_channels):
        if in_channels < 32:
            return None
        num_classes = self.num_classes
        return nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(in_channels * 6 * 6, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes)
        )

    def train_setup_with_auxiliary(self, prm):
        self.auxiliary_head = self._create_auxiliary_head(self.in_channels)
        self.train_setup(prm)
        self.auxiliary_head = self._create_auxiliary_head(self.in_channels)

    def forward_with_auxiliary(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x_auxiliary = x.clone()
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        if self.auxiliary_head is not None:
            x_auxiliary = self.auxiliary_head(x_auxiliary)
        return x, x_auxiliary

    def learn_with_auxiliary(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs, outputs_auxiliary = self.forward_with_auxiliary(inputs)
            loss = self.criteria[0](outputs, labels)
            if self.auxiliary_head is not None:
                loss_auxiliary = self.criteria[0](outputs_auxiliary, labels)
                loss += 0.4 * loss_auxiliary
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def get_auxiliary_head(self):
        return self.auxiliary_head

    def get_auxiliary_loss_fn(self):
        return nn.CrossEntropyLoss()

    def get_auxiliary_optimizer(self, prm):
        lr
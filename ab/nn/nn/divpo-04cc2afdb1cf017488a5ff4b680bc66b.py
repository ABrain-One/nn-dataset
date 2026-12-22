import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

    def get_momentum(self, prm):
        return prm.get('momentum', 0.9)

    def get_dropout(self, prm):
        return prm.get('dropout', 0.2)

    def get_input_resolution(self):
        # Use the in_channels for CIFAR-10 (3 for RGB)
        return 32

    def get_output_resolution(self):
        return 6

    def get_hyperparameters(self):
        return {'lr': self.get_learning_rate(None), 'momentum': self.get_momentum(None)}

    def get_regularization(self, prm):
        return {'weight_decay': prm.get('weight_decay', 0.0)}

    def get_hyperparameters_with_reg(self, prm):
        reg = self.get_regularization(prm)
        hp = self.get_hyperparameters()
        hp.update(reg)
        return hp

    def supported_hyperparameters_with_reg(self):
        return self.supported_hyperparameters() | self.get_regularization(None).keys()

    def get_best_learning_rate(self, prm, train_data):
        best_loss = float('inf')
        best_lr = None
        for lr in [1e-4, 1e-3, 1e-2, 1e-1]:
            self.train_setup({'lr': lr, **prm})
            self.learn(train_data)
            valid_loss = self.evaluate(train_data)
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_lr = lr
            self.learn_setup(prm)  # Reset to original lr for next loop iteration
        return best_lr

    def evaluate(self, val_data):
        self.eval()
        total_loss = 0
        with torch.no_grad():
            for inputs, labels in val_data:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self(inputs)
                loss = self.criteria[0](outputs, labels)
                total_loss += loss.item() * labels.size(0)
        return total_loss / len(val_data.dataset)

    def get_regularized_hyperparameters(self, prm):
        best_lr = self.get_best_learning_rate(prm, None)
        hp = self.get_hyperparameters_with_reg(prm)
        hp['lr'] = best_lr
        return hp

    def design_architecture(self, in_shape, out_shape, prm):
        self.train_setup(self.get_regularized_hyperparameters(prm))
        layers = []
        in_channels = self.in_channels
        prev_channels = 32
        in_resolution = self.get_input_resolution()

        layers.append(('conv', nn.Conv2d(in_channels, prev_channels, kernel_size=3, padding=1)))
        layers.append(('bn', nn.BatchNorm2d(prev_channels)))
        layers.append(('relu', nn.ReLU(inplace=True)))

        block_args = {
            'in_channels': prev_channels,
            'out_channels': prev_channels,
            'stride': 1,
            'next_stride': 1,
            'next_channels': prev_channels
        }

        def channel_strategy(channels, stride):
            if stride == 1:
                return channels
            return (channels // 2) * 2

        def block_strategy(block_args, stride):
            if stride == 1:
                return block_args
            return {
                'in_channels': block_args['out_channels'],
                'out_channels': channel_strategy(block_args['out_channels'], stride),
                'stride': stride,
                'next_stride': 2,
                'next_channels': channel_strategy(block_args['out_channels'], stride)
            }

        # Define a simple block for consistency
        class Block(nn.Module):
            def __init__(self, in_channels, out_channels, stride, next_stride, next_channels):
                super(Block, self).__init__()
                self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(out_channels)
                self.relu = nn.ReLU(inplace=True)
                self.conv2 = nn.Conv2d(out_channels, next_channels, kernel_size=3, stride=next_stride, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(next_channels)
                self.stride = stride

            def forward(self, x):
                if self.stride != 1:
                    x = self.relu(self.bn1(self.conv1(x)))
                x = self.relu(self.bn2(self.conv2(x)))
                return x

        # Example block to follow for feature engineering
        block = Block(block_args['in_channels'], block_args['out_channels'], block_args['stride'], block_args['next_stride'], block_args['next_channels'])
        layers.append(('block', block))
        in_resolution = self.get_output_resolution()
        in_channels = block_args['out_channels']
        prev_channels = block_args['out_channels']

        # Define the rest of the feature extractor
        # ... (complete implementation, ensuring total params <=
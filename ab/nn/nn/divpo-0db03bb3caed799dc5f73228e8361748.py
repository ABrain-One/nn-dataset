import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, use_bn=True):
        super(Block, self).__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=(not use_bn)),
            nn.ReLU(inplace=True)
        ]
        if use_bn:
            layers.insert(1, nn.BatchNorm2d(out_channels))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        self.features = nn.Sequential(
            # Derive the first conv's input channels from in_shape
            nn.Conv2d(in_channels=in_shape[1], out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128),
            nn.MaxPool2d(2, 2),
            Block(128, 256),
            nn.MaxPool2d(2, 2),
            Block(256, 512),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(512 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, 100)
        )
        self.to(device)

        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __next_block_id__(self):
        for name, module in self.features.named_children():
            if isinstance(module, Block):
                return name.split('.')[-1]
        return None

    def __add_block_after__(self, after_block_id):
        if after_block_id == self.__next_block_id__():
            return False
        after_block = None
        for name, module in self.features.named_children():
            if isinstance(module, Block) and name.split('.')[-1] == after_block_id:
                after_block = module
                break
        if not after_block:
            raise ValueError(f'Block {after_block_id} not found')
        new_block = Block(
            in_channels=after_block.conv[-2].out_channels,
            out_channels=after_block.conv[-2].out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            use_bn=True
        )
        self.features.add_module(f'features.{len(list(self.features.children()))}', new_block)
        return True

    def register_hooks(self):
        self.features.register_forward_hook(self.forward_hook)
        for name, module in self.features.named_children():
            if isinstance(module, Block):
                module.conv[-1].register_forward_hook(self.forward_hook)

    def forward_hook(self, module, input, output):
        if isinstance(module, Block) and len(input) > 0:
            self.hook_features = input[0]
        elif isinstance(module, nn.Linear):
            self.hook_classifier = output

    def learn_and_add_block(self, train_data, prm):
        self.train_setup(prm)
        self.learn(train_data)
        best_acc = 0.0
        best_block = None
        for block_id in [None] + list(self.__next_block_id__()):
            if not block_id or self.__add_block_after__(block_id):
                self.register_hooks()
                self.learn(train_data)
                if self.hook_classifier and self.hook_features:
                    with torch.no_grad():
                        layer_weights = self.hook_classifier.t() @ self.hook_features
                        top5 = torch.topk(layer_weights, 5).indices.cpu().numpy()
                        top1 = np.argmax(layer_weights.cpu().numpy())
                        acc = (top1 in top5).mean()
                        if acc > best_acc:
                            best_acc, best_block = acc, block_id
                self.features.remove(self.hook_features)
                if self.hook_classifier:
                    self.features.remove(self.hook_classifier)
        return best_block
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first C x H x W
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.conv1 = nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1)
        self.batchnorm1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.5))
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.batchnorm2 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )
        self.momentum = prm.get('momentum', 0.9)
        self.learning_rate = prm.get('lr', 0.01)

    def add_block(self, block):
        import importlib
        module = importlib.import_module('models.blocks')
        for name, _Block in getattr(module, 'BLOCKS').items():
            if block == name:
                setattr(self, name, _Block(self.conv2, self.batchnorm1, self.relu))

    def train_setup(self, prm):
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(), lr=self.learning_rate, momentum=self.momentum)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def forward(self, x):
        x = self.stem(x)
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.dropout(x)
        x = self.conv3(x)
        x = self.batchnorm2(x)
        x = self.maxpool(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def _block(self):
        return Block(self.conv2, self.batchnorm1, self.relu)

    class Block(nn.Module):
        def __init__(self, conv2, batchnorm1, relu):
            super().__init__()
            self.conv2 = conv2
            self.batchnorm1 = batchnorm1
            self.relu = relu

        def forward(self, x):
            x = self.conv2(x)
            x = self.batchnorm1(x)
            x = self.relu(x)
            return x
        def supported_hyperparameters():
            return ['lr','momentum']
        def learn(self, train_data, lr, momentum):
            for epoch in range(1, 21):
                for imgs, labels in train_data:
                    loss = self.training_update(imgs, labels, lr, momentum)
                print(epoch, loss.item())
        def training_update(self, imgs, labels, lr, momentum):
            self.edit_mlp(imgs)
            loss = self.training_forward(imgs, labels)
            self.parameters_update(imgs.shape[0], lr, momentum)
            return loss
        def edit_mlp(self, imgs):
            pass
        def training_forward(self, imgs, labels):
            pass
        def parameters_update(self, batch_size, lr, momentum):
            for w in self.parameters():
                w.grad.zero_()
            mlp2 = self.mlp2()
            output = self.forward(imgs.half())
            loss = F.cross_entropy(output, labels, reduction='mean')
            loss.backward()
            eta = batch_size * lr
            for w in self.parameters():
                w.data.half().add_(w.half().grad.data, alpha=-eta)
                w.data.clamp_(-momentum, momentum)
            return loss
        def mlp2(self):
            mlp2 = self.clone()
            mlp2.train()
            return mlp2
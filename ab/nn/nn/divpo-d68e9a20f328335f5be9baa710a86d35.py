import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32, 3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(32, 64, 3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(64, 128, 3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(128, 256, 3, padding=1),
            nn.MaxPool2d(2, 2)
        )
        self.head = nn.Linear(256, num_classes)
        self.to_device(prm)

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))  # global average pooling
        x = self.head(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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
            self.optimizer.step()

    def to_device(self, prm):
        self.dropout = prm.get('dropout', 0.0)
        self.dropout_layer = nn.Dropout2d(p=self.dropout) if self.dropout > 0.0 else nn.Identity()

    def supported_hyperparameters(self):
        return {'lr', 'momentum', 'dropout'}

    class EvalBlock(nn.Module):
        def __init__(self, block):
            super().__init__()
            self.block = block

        def forward(self, x):
            return self.block(x)

    def fuse_conv_bn(self, conv, bn):
        fused = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True
        )

        w_conv = conv.weight.clone().view(conv.out_channels, -1).transpose(0, 1)
        w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
        fused.weight.data = torch.mm(w_bn, w_conv).view(fused.weight.size())
        if conv.bias is None:
            fused.bias.data = torch.mm(w_bn, (bn.weight.div(torch.sqrt(bn.running_var))).view(-1, 1)).view(fused.bias.size())
        else:
            fused.bias.data = torch.mm(w_bn, conv.bias.view(-1, 1)).view(fused.bias.size())

        return fused

    def fuse(self, block):
        if isinstance(block, Block):
            if block.block[0].groups == 1:
                fused = self.fuse_conv_bn(block.block[0], block.block[1])
                block.block = nn.Sequential(
                    EvalBlock(fused),
                    block.block[2],
                    block.block[3]
                )
        else:
            for b in block.children():
                self.fuse(b)

    def fuse_modules(self):
        self.fuse(self)
        if self.dropout > 0.0:
            self.dropout_layer = nn.Dropout2d(p=self.dropout)
        else:
            self.dropout_layer = nn.Identity()
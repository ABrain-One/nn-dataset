import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(self.in_channels, 32, kernel_size=3, stride=1, padding=1)
        self.gn1 = nn.GroupNorm(32, 32)
        self.act1 = nn.ReLU()
        self.zeropad1 = nn.ReflectionPad2d(1)
        self.ds1 = nn.Conv2d(32, 64, kernel_size=3, stride=2)
        self.gn2 = nn.GroupNorm(64, 64)
        self.act2 = nn.ReLU()
        self.zeropad2 = nn.ConstantPad2d(0, 1)
        self.acb2 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=0)  # A convolutional bottleneck
        self.gn3 = nn.GroupNorm(64, 64)
        self.act3 = nn.ReLU()
        self.zeropad3 = nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1)
        self.rs = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2, padding=0)  # Resize block
        self.gn4 = nn.GroupNorm(64, 64)
        self.act4 = nn.ReLU()
        self.acb4 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)  # Another convolutional bottleneck
        self.gn5 = nn.GroupNorm(64, 64)
        self.act5 = nn.ReLU()
        self.zeropad4 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1)
        self.asb = nn.Conv2d(128, 64, kernel_size=1, stride=1, padding=0)  # Attention block
        self.gn6 = nn.GroupNorm(64, 64)
        self.act6 = nn.ReLU()
        self.nhwc = nn.Conv2d(64, self.num_classes, kernel_size=1, stride=1, padding=0)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.train_setup(prm)

    def forward(self, x):
        x = self.stem(x)
        x = self.gn1(x)
        x = self.act1(x)
        x = self.zeropad1(x)
        x = self.ds1(x)
        x = self.gn2(x)
        x = self.act2(x)
        x_2 = self.zeropad2(x)
        x = self.acb2(x)
        x = self.gn3(x)
        x = self.act3(x)
        x = self.zeropad3(x)
        x = self.rs(x)
        x = self.gn4(x)
        x = self.act4(x)
        x = self.acb4(x)
        x = self.gn5(x)
        x = self.act5(x)
        x = self.zeropad4(x)
        x = self.asb(x)
        x = self.gn6(x)
        x = self.act6(x)
        x = self.nhwc(x)
        x = self.avgpool(x)
        return x.view(x.size(0), self.num_classes)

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
            nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, has_residual, has_projection, norm_fn):
        super().__init__()
        self.kernel_size = kernel_size
        self.has_residual = has_residual
        self.norm1 = norm_fn(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm2 = norm_fn(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=padding)
        
        if has_projection:
            self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=stride, stride=stride)
        else:
            self.proj = nn.Identity()
    
    def forward(self, x):
        identity = x
        
        out = self.norm1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.conv2(out)
        out += self.proj(identity)
        
        return self.relu(out)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (B, C, H, W)
        num_classes = int(out_shape[0])  # number of target classes
        stem_channels = 64
        
        # Stem convolution
        self.stem = nn.Conv2d(in_channels, stem_channels, kernel_size=7, stride=2, padding=3)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Building residual blocks
        self.blocks = nn.Sequential(
            Block(stem_channels, 64, kernel_size=3, stride=1, padding=1, has_residual=False, has_projection=True, norm_fn=nn.BatchNorm2d),
            Block(64, 64, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, norm_fn=nn.BatchNorm2d),
            Block(64, 128, kernel_size=3, stride=2, padding=1, has_residual=True, has_projection=True, norm_fn=nn.BatchNorm2d),
            Block(128, 128, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, norm_fn=nn.BatchNorm2d),
            Block(128, 256, kernel_size=3, stride=2, padding=1, has_residual=True, has_projection=True, norm_fn=nn.BatchNorm2d),
            Block(256, 256, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, norm_fn=nn.BatchNorm2d),
            Block(256, 256, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, norm_fn=nn.BatchNorm2d),
            Block(256, 512, kernel_size=3, stride=2, padding=1, has_residual=True, has_projection=True, norm_fn=nn.BatchNorm2d),
            Block(512, 512, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, norm_fn=nn.BatchNorm2d),
            Block(512, 512, kernel_size=3, stride=1, padding=1, has_residual=True, has_projection=False, norm_fn=nn.BatchNorm2d)
        )
        
        # Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(512, num_classes)
        self.lr = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = self.maxpool(self.relu(x))
        x = self.blocks(x)
        x = self.avgpool(x)
        return self.classifier(x.view(x.size(0), -1))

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
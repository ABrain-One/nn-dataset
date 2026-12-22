import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels*expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels*expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels*expansion, in_channels*expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels*expansion, bias=False),
            nn.BatchNorm2d(in_channels*expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels*expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        out = self.bottleneck(x)
        out = self.relu(out)
        return out

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2)
        )
        self.classifier = nn.Linear(256, num_classes)
        self.dropout_value = prm.get('dropout', 0.0)

    def forward(self, x):
        x = self.stem(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        if self.dropout_value > 0:
            x = torch.nn.functional.dropout(x, p=self.dropout_value, training=self.training)
        return self.classifier(x)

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

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, dropout, forward_expansion, forward_dropout):
        super(TransformerBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_size, heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Dropout(forward_dropout),
            nn.Linear(forward_expansion * embed_size, embed_size),
            nn.Dropout(dropout)
        )

    def forward(self, value, key, query, mask):
        attention = self.attention(query, key, value, attn_mask=mask)[0]
        x = self.norm1(attention + query)
        forward = self.feed_forward(x)
        out = self.norm2(forward + x)
        return out

class EdgeDetector(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(EdgeDetector, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)
        return out

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super(ConvBlock, self).__init__()
        self.bottleneck = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * expansion, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, in_channels * expansion, kernel_size=3, stride=stride, padding=1, groups=in_channels * expansion, bias=False),
            nn.BatchNorm2d(in_channels * expansion),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_channels * expansion, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        out = self.bottleneck(x)
        out = self.relu(out)
        return out

class TransformerNet(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(TransformerNet, self).__init__()
        self.device = device
        self.features = TransformerBlock(
            embed_size=64,
            heads=8,
            dropout=0.1,
            forward_expansion=4,
            forward_dropout=0.1
        )
        
        edge_detector = EdgeDetector(in_shape[1], 16)
        conv_block = ConvBlock(16, 64, stride=2)
        edge_detector2 = EdgeDetector(64, 32)
        conv_block2 = ConvBlock(32, 128, stride=2)
        edge_detector3 = EdgeDetector(128, 32)
        conv_block3 = ConvBlock(32, 64, stride=2)
        edge_detector4 = EdgeDetector(64, 16)
        
        in_channels = 16
        out_channels = in_channels // 2
        
        self.edge_detector1 = nn.Sequential(
            *[edge_detector, conv_block]
        )
        
        self.edge_detector2 = nn.Sequential(
            *[edge_detector2, conv_block2]
        )
        
        self.edge_detector3 = nn.Sequential(
            *[edge_detector3, conv_block3]
        )
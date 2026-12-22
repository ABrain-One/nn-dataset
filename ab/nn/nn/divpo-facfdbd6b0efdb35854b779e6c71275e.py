import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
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
        return self.relu(self.bottleneck(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            Block(32, 32, expansion=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        self.layer1 = self._make_layer(32,  32, 3, stride=1)
        self.layer2 = self._make_layer(32,  64, 4, stride=2)
        self.layer3 = self._make_layer(64, 128, 6, stride=2)
        self.layer4 = self._make_layer(128, 256, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(256, num_classes)

        self._initialize_weights()

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [Block(in_channels, out_channels, stride)]
        for _ in range(blocks - 1):
            layers.append(Block(out_channels, out_channels, expansion=1))
        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

# This is the unique design we are required to submit.
class AnalyzeResult:
    def __init__(self, start_index: int, end_index: int, kernel_size: int, stride: int, padding: int):
        self.start_index = start_index
        self.end_index = end_index
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def __repr__(self):
        return (
            f"AnalyzeResult(start_index={self.start_index}, end_index={self.end_index}, "
            f"kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding})"
        )

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, blocks: int, start_index: int = 0) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.start_index = start_index
        self.analyze_results = []
        self.block_size = 0
        self.block_length = 0
        self.block_stride = 0
        self.block_padding = 0

        self.analyze_results = self.make_analyze_list(blocks, start_index)

        for i in range(blocks):
            self.blocks.append(self.make_block(self.analyze_results[i]))

        self.block_size = self.analyze_results[-1].end_index - self.analyze_results[0].start_index

        if blocks > 1:
            self.block_length = self.analyze_results[1].start_index - self.analyze_results[0].end_index

        if blocks > 2:
            self.block_stride = self.analyze_results[2].stride
            self.block_padding = self.analyze_results[2].padding

    def make_analyze_list(self, block_count: int, start_index: int) -> list:
        ans_list = []
        self.block_size = block_count

        if block_count > 1:
            ans_list.append(AnalyzeResult(start_index, start_index + 1, 1, 1, 0))

        if block_count > 2:
            ans_list.append(AnalyzeResult(start_index + 1, start_index + 2, 3, 1, 1))

        return ans_list

    def make_block(self, analyze_result: AnalyzeResult) -> nn.Sequential:
        block = nn.Sequential()

        block.add_module("conv1", nn.Conv2d(
            self.in_channels,
            self.out_channels,
            kernel_size=analyze_result.kernel_size,
            stride=analyze_result.stride,
            padding=analyze_result.padding,
            bias=False
        ))

        block.add_module("bn1", nn.BatchNorm2d(self.out_channels))
        block.add_module("relu1", nn.ReLU(inplace=True))

        block.add_module("conv2", nn.Conv2d(
            self.out_channels,
            self.out_channels,
            kernel_size=analyze_result.kernel_size,
            stride=analyze_result.stride,
            padding=analyze_result.padding,
            bias=False
        ))

        block.add_module("bn2", nn.BatchNorm2d(self.out_channels))
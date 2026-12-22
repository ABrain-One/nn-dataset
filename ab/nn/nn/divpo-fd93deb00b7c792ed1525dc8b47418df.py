import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from in_shape, do NOT hardcode
        num_classes = int(out_shape[0])
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(32, 64, stride=2),
            Block(64, 128, stride=2),
            Block(128, 256, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __add_group(self, in_channels):
        layers = []
        for _ in range(4):
            layers.append(Block(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels))
        return nn.Sequential(*layers)

    def __add_downsample(self, in_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(in_channels)
        )

    def __create_layer(self, in_channels, out_channels, stride=1, downsample=None):
        layers = []
        layers.append(Block(in_channels, out_channels, kernel_size=3, padding=1, stride=stride))
        if downsample is not None:
            layers.append(downsample)
        return nn.Sequential(*layers)

    def __create_res_block(self, in_channels, out_channels, stride=1):
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = self.__add_downsample(out_channels)
        layers = [
            self.__create_layer(in_channels, out_channels, stride, downsample),
            Block(out_channels, out_channels, groups=out_channels)
        ]
        return nn.Sequential(*layers)

    def __create_res_blocks(self, in_channels, out_channels, repeat, stride=1):
        layers = []
        for i in range(repeat):
            if i == 0:
                layers.append(self.__create_res_block(in_channels, out_channels, stride if i == 0 else 1))
            else:
                layers.append(self.__create_res_block(out_channels, out_channels))
        return nn.Sequential(*layers)

    def __create_res_blocks_for_stage(self, stage_index, stage_config):
        in_channels = self.in_channels_per_stage[stage_index]
        out_channels = stage_config['out_channels']
        repeat = stage_config['repeat']
        stride = stage_config['stride'] if stage_index == 0 else 1
        return self.__create_res_blocks(in_channels, out_channels, repeat, stride)

    def __create_stage(self, stage_index, stage_config):
        blocks = self.__create_res_blocks_for_stage(stage_index, stage_config)
        return nn.Sequential(blocks)

    def _build_stages(self, in_channels, stages_config):
        self.in_channels_per_stage = [in_channels]
        for i, stage_config in enumerate(stages_config):
            out_channels = stage_config['out_channels']
            repeat = stage_config['repeat']
            stride = stage_config['stride'] if i == 0 else 1
            stage = self.__create_stage(i, stage_config)
            self.in_channels_per_stage.append(out_channels)
            setattr(self, 'stage{}'.format(i + 1), stage)

    def design(self):
        stages_config = [
            {'out_channels': 64, 'repeat': 2, 'stride': 1},
            {'out_channels': 128, 'repeat': 2, 'stride': 2},
            {'out_channels': 256, 'repeat': 2, 'stride': 2},
            {'out_channels': 512, 'repeat': 2, 'stride': 2}
        ]
        self._build_stages(32, stages_config)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def __repr__(self):
        return "{}(num_classes={}, in_channels={})".format(
            self.__class__.__name__, self.num_classes, self.in_channels
        )

def supported_hyperparameters():
    return {'lr', 'momentum'}
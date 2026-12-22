import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._make_layer(32, 32, 2)
        self.layer2 = self._make_layer(32, 64, 2)
        self.layer3 = self._make_layer(64, 128, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])

        self._init_weight()

        self.train_param = {}
        self._construct_from_cfg(prm)

    def _make_layer(self, inplanes, planes, blocks):
        layers = [nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1)]
        layers.append(nn.ReLU(inplace=True))
        for _ in range(blocks):
            layers.append(nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def _init_weight(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def _construct_from_cfg(self, cfg):
        if cfg is None:
            return

        for key, value in cfg.items():
            if not isinstance(value, (list, tuple)):
                value = [value]

            if key == 'lr':
                self.train_param['lr'] = value[0]
            elif key == 'momentum':
                self.train_param['momentum'] = value[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def supported_hyperparameters(self):
        return {'lr', 'momentum'}

    def get_lr(self):
        return [group['lr'] for group in self.optimizer.param_groups]

    def set_lr(self, lr):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

    def get_momentum(self):
        return self.optimizer.state_dict()['momentum']

    def set_momentum(self, momentum):
        for param_group in self.optimizer.param_groups:
            param_group['momentum'] = momentum

    def get_norm_type(self):
        return self.norm_type

    def get_drop_rate(self):
        return self.drop_rate

    def get_batch_size(self):
        return self.batch_size

    def get_model_size(self):
        return self.get_param_size()

    def get_param_size(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_depth(self):
        return self.depth

    def get_width(self):
        return self.width

    def get_num_classes(self):
        return self.num_classes

    def get_image_size(self):
        return self.image_size

    def get_input_channel(self):
        return self.in_channel

    def get_groups(self):
        return self.groups

    def get_base_channel(self):
        return self.base_channel

    def get_scale(self):
        return self.scale

    def get_se_ratio(self):
        return self.se_ratio

    def get_act_layer(self):
        return self.act_layer

    def get_norm_layer(self):
        return self.norm_layer

    def get_avg_pool(self):
        return self.avg_pool

    def get_drop_path(self):
        return self.drop_path

    def get_drop_connect_rate(self):
        return self.drop_connect_rate

    def get_use_act_in_conv(self):
        return self.use_act_in_conv

    def get_use_act_in_conv_last_layer(self):
        return self.use_act_in_conv_last_layer

    def get_use_act_in_bn(self):
        return self.use_act_in_bn

    def get_use_bn(self):
        return self.use_bn

    def get_conv_type(self):
        return self.conv_type

    def get_group_conv_type(self):
        return self.group_conv_type

    def get_res_layer(self):
        return self.res_layer

    def get_se_block(self):
        return self.se_block

    def get_down_sample(self):
        return self.down_sample

    def get_down_sample_rate(self):
        return self.down_sample_rate

    def get_down_sample_type(self):
        return self.down_sample_type

    def get_use_bn_in_conv(self):
        return self.use_bn_in_conv

    def get_norm_layer_type(self):
        return self.norm_layer_type

    def get_norm_type(self):
        return self.norm_type

    def get_act_type(self):
        return self.act_type

    def get_norm_momentum(self):
        return self.norm_momentum

    def get_norm_epsilon(self):
        return self.norm_epsilon

    def get_dropout(self):
        return self.dropout

    def get_drop_path(self):
        return self.drop_path

    def get_drop_path_rate(self):
        return self.drop_path_rate

    def get_drop_connect_rate(self):
        return self.drop_connect_rate

    def get_drop_path_in_attn(self):
        return self.drop_path_in_attn

    def get_drop_path_in_ffn(self):
        return self.drop_path_in_ffn
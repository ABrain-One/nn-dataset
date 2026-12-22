import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1,
                      groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from argument
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
            InvertedResidual(64, 64, 1, 2),
            InvertedResidual(64, 64, 1, 2),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self._drop_rate = prm.get('dropout', 0.0)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Please define the following helper layer (a combination of existing or novel blocks):
# CrossSEModule(dim), similar in pattern to attn.* below, but channel-wise SE.
# The provided base/known blocks include: [*attn.,
# ATimeAttn(dim=inp, dim_out=out, h=0),
# InvertedResidual(in_c,
#                  out_c, stride, exp_ratio,
#                  kernel=3, padding=1, norm_last_layer=0,
#                  layer_scale=*0..1,
#                  norm=('bn', 0, 1, 0, 1e-6),
#                  act=('hardswish', 1.0, 0, 0.5)),
# and immediately available constants:
# 2==C2_NUM_GROUPS, self.D_out==self.dim_out
# 
# Your target is to design a 500000-byte TinyCV model for the first
# (best-performing shape/variant for latency; 4-5% of average edge inference time)
# after training on CIFAR-100 (this repo).
# The highest-level block you may use is *after* the primary
# (e.g. RepConv(self), C2f(self), DyConv(self),
# or final class (e.g. C2(self) to project weights for RepConv[f]*
# *before* any attr.fetch or attr.dim() (e.g.,
# (attr.fetch(f)(*self.attr_dims_f) + attr.fetch(f)
# *before* other primary blocks (e.g. *not*
# C2.C2f(self.c_m=2, d=f, n=n) { f=self.get(attr.fetch(i), i, n=n) }).
# You may use any functional.linear-post-layer or GELU/PReLU/RELU.
# The following layer class names are pre-defined, and you may define your own:
# {'AdaptiveChannelSEModule', 'ChannelWeightAttn', 'CloopAttn',
#  'DyReLU', 'DySoftmax', 'FReLU', 'GELU', 'InvertedReLU',
#  'PReLU', 'ReLU', 'ReluInPlace', 'Sloope', 'SoftmaxDy',
#  'SoftmaxDyV2', 'TReLU', 'TReLU2', 'TiReLU2', 'TiSoftmax2',
#  'TiSoftmaxDy2', 'TiSoftmaxDy2V2', 'TiSoftmaxDyV2',
#  'TiSoftmaxV2', 'ViSoftmaxDy', 'ViSoftmaxDyV2',
#  'ViSoftmaxDyV2_v2', 'ViSoftmaxV2', 'ViSoftmaxV2_v2',
#  'ViSoftmaxV2_v3', 'VitDy', 'VitDyV2', 'VitDyV2_v2',
#  'VitDy_v2', 'VitDy_v2_v2', 'VitDy_v2_v3', 'VitDyV2_v3',
#  'VitDy_v3', 'VitV2', 'VitV2_v2', 'VitV2_v3', 'Vit_v3'}
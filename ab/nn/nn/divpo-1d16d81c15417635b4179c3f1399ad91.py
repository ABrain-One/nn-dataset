import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            Block(32, 32),
            nn.MaxPool2d(2, 2),
            Block(32, 64, stride=2),
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            Block(64, 128, stride=2),
            Block(128, 128)
        )
        self.classifier = nn.Linear(128, out_shape[0])
        self.dropout = nn.Dropout(prm.get('dropout', 0.0))

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
        x = self.dropout(x)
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

def check_even_odd(data):
    assert data.get('even_odd')
    even_odd = data.pop('even_odd')
    assert even_odd in ['even', 'odd']
    assert (even_odd == 'even') != (data.get('parity', 1) % 2 != 0)
    return even_odd

def generate_blocks(even_odd, dim, groups=1):
    if even_odd == 'odd':
        return [
            nn.Sequential(
                Block(dim, dim, groups=groups),
                nn.BatchNorm2d(dim),
                nn.ReLU(inplace=True)
            )
        ]
    else:
        return [
            nn.Sequential(
                Block(dim, dim, groups=groups),
                nn.BatchNorm2d(dim)
            ),
            nn.ReLU(inplace=True)
        ]

def block_key(k):
    return k.replace('0_', '2_').replace('1_', '3_')

def block_val(v, k):
    v_val = v
    if isinstance(v, (list, tuple)):
        if len(v) > 1:
            v_val = [v[int(k[-1])]]
        else:
            v_val = v[0]
    if isinstance(v_val, list):
        v_val = v_val[0]
    return v_val

def get_block_group(group, prefix, train_data, prm, device):
    blocks = None
    for (k, v) in sorted(group.items(), key=lambda x: x[0]):
        if not k.startswith(prefix): continue
        block_prefix = block_key(k)
        b_type = block_prefix.split('_')[1]
        b_params = {k[len(block_prefix)+1:]: v for k, v in sorted(group.items()) if k.startswith(block_prefix)}
        b_dim = b_params.pop('dim')
        if b_type == '0':
            even_odd = check_even_odd(b_params)
            blocks = generate_blocks(even_odd, b_dim)
        else:
            b_groups = int(b_params['groups'])
            for block in blocks:
                if b_type == '2':
                    block.add_module('2', Block(b_dim, b_dim, groups=b_groups))
                elif b_type == '3':
                    if isinstance(block[-1], (list, tuple)):
                        block[-1] = [b_groups]
                    else:
                        block[-1] = b_groups
                    block[-2] = nn.BatchNorm2d(b_dim)
                else:
                    raise ValueError(f'Invalid block type {b_type}')
    if blocks is None:
        return None
    NetClass = Net
    if blocks[0][0].block != blocks[1][0].block:
        NetClass = lambda : nn.Sequential(*blocks)
    net = NetClass(in_shape=(1, 32, 32), out_shape=(2,), prm=prm, device=device)
    NetClass.__name__ = f'Net{len(blocks)}'
    return net

class CheckpointFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, net, prm, device, train_data):
        ctx.net = net
        ctx.prm = prm
        ctx.device = device
        ctx.train_data = train_data
        ctx.even_odd_prefixes = ['0_', '1_']
        ctx.block_params = {
            'dim': 32,
            'groups': 1,
            'even_odd': 'odd',
            'parity': 1,
        }
        return get_block_group(ctx.block_params, ctx.even_odd_prefixes[0], train_data, prm, device)

    @staticmethod
    def symbolic(g, net, prm, device, train_data):
        return CheckpointFunction.forward(CheckpointFunction.forward, net, prm, device, train_data)

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is not None:
            ctx.net.train_setup(ctx.prm)
            ctx.net.learn(ctx.train_data)
        return None, None, None, None
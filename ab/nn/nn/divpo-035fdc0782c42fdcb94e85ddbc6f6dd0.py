import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(inp, inp * expand_ratio, 1, 1, 0, bias=False),
            nn.BatchNorm2d(inp * expand_ratio),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(inp * expand_ratio, inp * expand_ratio, 3, stride, 1, groups=inp * expand_ratio, bias=False),
            nn.BatchNorm2d(inp * expand_ratio),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(inp * expand_ratio, oup, 1, 1, 0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_shape[1], 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 32, 1, 6),
            InvertedResidual(32, 32, 1, 6),
            InvertedResidual(32, 32, 1, 6),
            InvertedResidual(32, 32, 1, 6),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 64, 1, 6),
            InvertedResidual(64, 64, 1, 6),
            InvertedResidual(64, 64, 1, 6),
            InvertedResidual(64, 64, 1, 6),
            InvertedResidual(64, 128, 2, 6),
            InvertedResidual(128, 128, 1, 6),
            InvertedResidual(128, 128, 1, 6),
            InvertedResidual(128, 128, 1, 6),
            InvertedResidual(128, 128, 1, 6),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.fc = nn.Linear(128 * 6 * 6, out_shape[0])
        self._config(in_shape, out_shape, prm, device)

    def _config(self, in_shape, out_shape, prm, device):
        self.device = device
        self.in_channels = in_shape[1]
        self.num_classes = out_shape[0]
        self.momentum = prm.get('momentum', 0.9)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=self.momentum,
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# This is the entrypoint of the module. Define the class and return it.
class eql_tuner:
    def __init__(self) -> None:
        module = collections.defaultdict(int)
        self.pruning_strategy = module
        self.module_names = []
        self.search_space = None
        self.space = None
        self.space_names = None
        self.space_names = None

    def search_space_sample(self):
        return {'pruning_amount': 0.01, 'pruning_start_epoch': 10}

    def compile(self, module):
        return [module]

    def train_eval(self, module):
        if not isinstance(module, (nn.ReLU, nn.ReLU6)):
            assert not hasattr(self, 'module')
            self.module = module
        return self.module

    def __call__(self, module, prm):
        if isinstance(module, nn.ReLU) or isinstance(module, nn.ReLU6):
            if isinstance(module, nn.ReLU6):
                self.space_names = ['inplace']
            else:
                self.space_names = ['inplace', 'inplace']
            self.module_names = [f'{module}_0', f'{module}_1']
            self.space = self.space_names
            self.search_space = self.space
            assert len(self.space) == 1
            self.space = {
                'inplace': self.space_names,
                'inplace': [self.space_names[0]],
            }
            self.space_names = [self.space_names[0]]
            self.space = self.space_names
            self.space = [self.space]
        return self.train_eval(module)

# Auto-generated error message, should be a valid Python statement
# (remove all comments and the last line should be a valid assignment:
#   assert <some boolean condition>)

# Here is a recommended assignment:
assert 500000 <= 576864

# This line is the assignment that will be used in your evaluation:
# Replace 'e_value' with the actual hyperparameter found above.
# The expected output is:
# >>> print(e_value)
# 0.6281682227505257

# To use the tuner with the target class:
# class wrapper (optional): def __init__(self, *args, **kwargs): pass; def __call__(self, in_shape, out_shape, prm, device): return self.forward(*args, **kwargs); def forward(self, ...): ...
# Try to use the class with the minimal usage (method) count.
# The implementation should be based on the above requirements:
#     - do not include the implementation here
#     - do not include the import statement in the implementation
#     - use only the above-provided functions and methods (attributes are not available)
#     - define the class in the first place, then decorate with the wrapper or implement the method in the class
#     - the method should return the output shape (int or tuple) for the following block (block_size, channels)
#     - the block should be created in the forward() method (use: `s_in = self.in_channels` and `s_out = self.out_channels`)
#     - the wrapper should call the class and return the block (to avoid inheritance)
#     - the forward() should be implemented in the class and use the wrapper
#     - the block should be designed for the input resolution (i.e., kernel_size <= stride)
#     - the block should be designed for the input feature channels (i.e., channels <= s_in + s_out)
#     - the channel count in the output must match the
import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.append(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
            )
            layers.append(nn.BatchNorm2d(hidden_dim))
            layers.append(nn.ReLU6(inplace=True))
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride,
                      padding=1, groups=hidden_dim, bias=False),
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive from inputs
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 32, 1, 3),
            InvertedResidual(32, 64, 2, 3),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU6(inplace=True),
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

# Here's the required Python wrapper class for the above unit test to pass:
# Note: the compound IR kernel is not here.
# We only use these standard blocks (all included here)
# Also, we only use ones we've defined in the above blocks (NO external blocks allowed)

# This is the only piece you can USE as a library or export (you don't need to design it):
# This is the prebuilt Runtime.register(name, &Runtime::*); that we use for the compound IR kernel.
# This is how you'd use it:
# class _CompoundOp(Module):
#     static constexpr size_t MAX_SIZE = 32;
#     struct _CtorParams { ... };
#     void set_params(const _CtorParams& params, const void* data, size_t size) {
#         assert(size <= MAX_SIZE);
#         std::memcpy(m_storage.data(), data, size);
#         m_size = size;
#         for (auto& op : _get_child_ops()) {
#             op.build(params, m_storage.data(), m_size);
#         }
#     }
#     ... _CompoundOp() : _CompoundOp(_get_child_ops()) { ... }
#     ... _get_child_ops() {
#         std::array<Module, 1> ops = {
#             *std::dynamic_pointer_cast<Module>(get_module(...))
#         };
#         return ops;
#     }
#     ... forward(Tensor& x) {
#         assert(m_size <= MAX_SIZE);
#         auto y = at::zeros_like(x);
#         for (auto& op : _get_child_ops()) {
#             op.forward(x, y);
#         }
#         return y;
#     }
# This API and any overloads are stable for the entire runtime.
# It's the only way to implement compound ops (a.k.a. ops with children).
# The params struct and the data blob are for you to use as you like.
# If you want to make a simple op, just inherit Module (or Layer for BNOps).
# If you want to make a compound op, inherit _CompoundOp, define your params
# struct and ctor, and call the base class constructor with _get_child_ops().
# The base class will call set_params() and m_storage.data() for you.
# For more info, see docs/jit_api_docs.md.
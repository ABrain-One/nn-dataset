import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(in_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = int(out_shape[0])
        self.model = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            Block(32),
            nn.MaxPool2d(2, 2),
            Block(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            Block(64),
            nn.MaxPool2d(2, 2),
            Block(64),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 2048),
            nn.Dropout(p=0.5),
            nn.Linear(2048, num_classes),
        )

    def forward(self, x):
        return self.model(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            self.optimizer.step()

# This block are required to make a valid module. DO NOT MODIFY CONTENT but MAKE SURE this block is part of the file's ending.
class BestModule(object):
    def __init__(self, module):
        self.module = module

    def __call__(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def forward(self, in_shape):
        """# Train specification
                   SHOULD BE EVALUATED IN A DICT-BASED ENVIRONMENT WITH KEYS:
                   - `prm` (expected types: dict)
                   - `device` (expected types: <class 'torch.device'>)
                   - `out_shape` (expected types: list)
                   - `data` (expected types: <class 'torch.utils.data.dataset.Subset'>)
                   MAY BE EVALUATED IN A DICT-BASED ENVIRONMENT WITH KEYS representing hyperparameters.

                   ## REQUIRED YIELD KEYS
                   - `model` (expected types: <class 'torch.nn.modules.module.Module'>)
                   - `learn` (expected types: <class 'function'>)

                   ## POSSIBLE EVALUATION KEYS
                   - `prm` (expected types: <class 'dict'>)

                   ## REQUIRED FUNCTION SIGNATURE
                   def forward(self, in_shape: list) -> dict:

                   ## REQUIRED ATTRIBUTES
                   - `model` (type: <class 'torch.nn.modules.module.Module'>)

                   ## REQUIRED METHODS
                   - train_setup(self, prm)

                   ## REQUIRED YIELD KEYS
                   - `model` (expected types: <class 'torch.nn.modules.module.Module'>)
                   - `learn` (expected types: <class 'function'>)

                   ## REQUIRED FUNCTION SIGNATURE
                   def __init__(self, module: <class 'torch.nn.modules.module.Module'>) -> None:

                   ## REQUIRED FUNCTION SIGNATURE
                   def __call__(self, *args, **kwargs) -> object: ...

                   ## REQUIRED METHODS
                   - train_setup(self, prm)

                   ## REQUIRED FUNCTION SIGNATURE
                   def forward(self, in_shape: list) -> dict: ...

                   ## REQUIRED ATTRIBUTES
                   - `model` (type: <class 'torch.nn.modules.module.Module'>)

                   ## REQUIRED METHODS
                   - train_setup(self, prm)"""
        in_channels = in_shape[1]
        prm = {'lr': 0.029703210598297983, 'momentum': 0.899509654663853}
        device = torch.device('cuda')
        out_shape = [10]
        data = torch.utils.data.dataset.Subset(None, [None])
        self = BestModule(self.__class__(Net(in_shape, out_shape, prm, device)))
        self.model = self.module
        self.learn = self.module.learn

        result = self.forward({
            'in_shape': in_channels,
            'out_shape': out_shape,
            'data': data,
            'prm': prm,
            'device': device
        })

        if 'model' not in result:
            raise ValueError(f"Result is missing 'model'. Result keys are: {list(result.keys())}")
        if 'learn' not in result:
            raise ValueError(f"Result is missing 'learn'. Result keys are: {list(result.keys())}")

        self.model = result['model']
        self.train_setup = self.module.train_setup
        return result
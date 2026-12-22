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
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, padding=1),
            nn.MaxPool2d(2, 2),
            Block(32, 64, groups=2),
            nn.MaxPool2d(2, 2),
            Block(64, 128, groups=4),
            nn.MaxPool2d(2, 2),
            Block(128, 256, groups=8),
            nn.MaxPool2d(2, 2)
        )
        self.block1 = nn.Sequential(
            Block(256, 256, kernel_size=3, padding=1, groups=16),
            Block(256, 256, kernel_size=3, padding=1, groups=16)
        )
        self.block2 = nn.Sequential(
            Block(256, 256, kernel_size=3, padding=1, groups=32),
            Block(256, 256, kernel_size=3, padding=1, groups=32)
        )
        self.classifier = nn.Linear(256, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
        x = self.classifier(x)
        return x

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

# This is the part of the code that will be run before the actual task.
# Do not change it.

# This class must exist, but the design is up to you.
class TrainingConfig:
    def __init__(self, prm, prm_opt):
        self.prm = prm
        self.prm_opt = prm_opt

class ModelConfig:
    def __init__(self, num_classes, in_shape):
        self.num_classes = num_classes
        self.in_shape = in_shape
        self.dataset_class = None

# The main part of the code that will be used for the task.
# Please define the "get_best_model" function to return the desired model.
# The model must be created with "in_shape" as an argument and should be ready to receive the following inputs:
#   - prm: a dictionary containing hyperparameters
#   - prm_opt: a dictionary containing the same keys as prm, with the possible values for each key
#   - device: a torch.device object
# The model should be trained with the given set of hyperparameters, return the best model with the provided learning rate.
# Use the training configuration class to create the model and set up training loops.
# The performance of the model is evaluated with the provided evaluation configuration class.
# The configuration class is provided with the same keys as prm, with the possible values for each key.
# The model must not exceed the provided number of parameters (e.g. for a model with one convolutional layer, the number of parameters is the number of weights and biases).
# The model must be edge-friendly (small depth, few layers, high precision).
# You can use this template to design a model that is edge-friendly (e.g. use a single skip-connection or use the same key for different features).
# All edge-friendly models must be trained to avoid "accuracy cliff" (do not use pretrained weights).
# The model must be trained with the provided hyperparameters.
# The model must use the provided hyperparameters in the range of the provided values (e.g. for "lr", use values between the "lr" and "lr_max" keys).
# The model should use a learning rate that is a multiple of 0.0025 (e.g. 0.0025, 0.0050, 0.0075).
# The model should use a momentum value between 0.7 and 0.9.
# The model should use a weight_decay value between 0.001 and 0.003.

def get_best_model(in_shape, prm, prm_opt, device):
    dataset_class = ModelConfig(num_classes=10, in_shape=in_shape).dataset_class
    TrainingConfig(prm=prm, prm_opt=prm_opt)

    # You can also use the following training configuration objects:
    #   prm_opt_dict = {k: v for k, v in prm_opt.items() if k in prm}
    #   prm_opt_dict["lr_max"] = max(v for v in prm_opt_dict.values()) * 2
    #   prm_opt_dict["momentum"] = 0.7 + (prm_opt_dict["momentum_max"] - 0.7) * 0.25
    #   prm_opt_dict["weight_decay"] = 0.001 + (prm_opt_dict["weight_decay_max"] - 0.001) * 0.002

    # This is the function you should return.
    model = Net(
        in_shape,
        out_shape=torch.Size([10]),
        prm=prm,
        device=device
    )
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params <= 500000, total_params
    return model
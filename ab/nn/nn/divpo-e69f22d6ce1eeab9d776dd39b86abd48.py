import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = []
        layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        for _ in range(blocks - 1):
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Generate a unique name for the model based on the input parameters
def get_model_name(in_shape, out_shape, prm):
    channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    height = in_shape[2]
    width = in_shape[3]
    num_classes = out_shape[0]
    params = 500000
    dropout = prm.get('dropout', 0.3)
    model_name = f'Net_C{channels}_H{height}_W{width}_N{num_classes}_P{params}_D{dropout:.2f}'
    return model_name

# The unique name for the model will be generated based on the input parameters
def get_unique_model_name(in_shape, out_shape, prm):
    return get_model_name(in_shape, out_shape, prm)

# This function will be called to generate the model
def train_setup(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = get_unique_model_name(in_shape, out_shape, prm)
    model = Net(in_shape, out_shape, prm, device)
    return model, model_name, prm

# The generated model will be returned by this function
def train_setup_wrapper(in_shape, out_shape, prm):
    return train_setup(in_shape, out_shape, prm)

# This is the exported function that will be used to generate the model
def create_model(in_shape, out_shape, prm):
    model, model_name, prm = train_setup_wrapper(in_shape, out_shape, prm)
    return model, model_name, prm

# This is the exported function that will be used to generate the model
def get_hyperparameters():
    return supported_hyperparameters()

# This is the exported function that will be used to generate the model
def get_model_name_func(in_shape, out_shape, prm):
    return get_unique_model_name(in_shape, out_shape, prm)

# This is the exported function that will be used to generate the model
def get_hyperparameters_func(in_shape, out_shape, prm):
    return supported_hyperparameters()

# This is the exported function that will be used to generate the model
def get_edge_latency():
    return 0.9

# This is the exported function that will be used to generate the model
def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# This is the exported function that will be used to generate the model
def get_params_per_layer():
    return 500000

# This is the exported function that will be used to generate the model
def get_train_setup_func():
    return train_setup_wrapper

# This is the exported function that will be used to generate the model
def get_train_data():
    return None

# This is the exported function that will be used to generate the model
def get_test_data():
    return None

# This is the exported function that will be used to generate the model
def get_target_accuracy():
    return 0.9

# This is the exported function that will be used to generate the model
def get_learning_rate():
    return 0.01

# This is the exported function that will be used to generate the model
def get_momentum():
    return 0.9

# This is the exported function that will be used to generate the model
def get_dropout():
    return 0.0

# This is the exported function that will be used to generate the model
def get_weight_decay():
    return 0.0

# This is the exported function that will be used to generate the model
def get_batch_size():
    return 32

# This is the exported function that will be used to generate the model
def get_num_epochs():
    return 10

# This is the exported function that will be used to generate the model
def get_input_size():
    return (3, 32, 32)

# This is the exported function that will be used to generate the model
def get_num_classes():
    return 10

# This is the exported function that will be used to generate the model
def get_num_workers():
    return 4

# This is the exported function that will be used to generate the model
def get_pin_memory():
    return True

# This is the exported function that will be used to generate the model
def get_prefetch_factor():
    return 2

# This is the exported function that will be used to generate the model
def get_persistent_workers():
    return False

# This is the exported function that will be used to generate the model
def get_shuffle():
    return True

# This is the exported function that will be used
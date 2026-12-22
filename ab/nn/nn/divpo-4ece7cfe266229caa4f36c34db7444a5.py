import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = int(out_shape[0])
        self.stem = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(128 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(4096, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0001)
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

    def get_complexity(self, shape):
        input_shape = (3,) + shape
        input_tensor = torch.zeros(input_shape)
        macs, params = profile(self, inputs=(input_tensor,), verbose=False)
        return macs, params

def profile(model, inputs, verbose=True):
    inputs = tuple(inputs)
    inputs = [inp.clone().detach().to(next(model.parameters()).device) for inp in inputs]
    depth = sorted(sum(p.numel() for p in model.parameters()) for model in [model] + model.children())[-1]
    macs, params = get_model_complexity_info(model, tuple(inp.shape[1:] for inp in inputs), as_strings=False, print_per_layer_stat=False)
    if verbose:
        print('{:<30} {:<8}'.format('Computational complexity: ', macs))
        print('{:<30} {:<8}'.format('Number of parameters: ', params))
        print('{:<30} {:<8}'.format('Depth: ', depth))
    return macs, params

def get_model_complexity_info(model, input_shape, input_dtype, as_strings=True, print_per_layer_stat=False):
    if isinstance(input_shape, list):
        input_shape = [torch.empty(size=(1, *in_shape), dtype=input_dtype) for in_shape in input_shape]
    else:
        input_shape = torch.empty(size=(1, *input_shape), dtype=input_dtype)
    if isinstance(model, nn.Sequential):
        model = model.cpu()
    else:
        model = model.cpu().eval()
    macs, params = tuple(x for x in get_model_complexity_info(model, input_shape, as_strings=as_strings, print_per_layer_stat=print_per_layer_stat, verbose=False))
    return macs, params

def supported_hyperparameters():
    return {'lr', 'momentum'}
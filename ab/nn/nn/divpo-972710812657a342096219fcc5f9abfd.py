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
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    model.to(device)
    return model, device

def get_input_shape(dataset):
    # Use in_shape format expected by the task (batch, channels, height, width)
    return (1, 3, 32, 32)

def design_model(in_shape, out_shape, prm):
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    prm_copy = prm.copy()
    prm_copy.setdefault('lr', 0.01)
    prm_copy.setdefault('momentum', 0.9)
    prm_copy.setdefault('weight_decay', 0.0005)
    total_params = count_params(net)
    next_layer_size = net.layer1[0].out_channels  # start from here for layer design

    while total_params <= 500000:
        for child_name, child_module in net.named_children():
            if 'layer' in child_name:
                for layer_idx, layer in enumerate(child_module):
                    if isinstance(layer, nn.Conv2d):
                        if total_params <= 500000:
                            in_channels = layer.in_channels
                            out_channels = layer.out_channels
                            kernel_size = layer.kernel_size
                            stride = layer.stride
                            padding = layer.padding

                            if total_params + out_channels * (in_channels * kernel_size[0] * kernel_size[1] + out_channels) <= 500000:
                                new_out_channels = out_channels
                            else:
                                new_out_channels = int((500000 - total_params) / (in_channels * kernel_size[0] * kernel_size[1] + out_channels))

                            if total_params + new_out_channels * (in_channels * kernel_size[0] * kernel_size[1] + new_out_channels) <= 500000:
                                net.layer1[layer_idx] = nn.Sequential(
                                    nn.Conv2d(in_channels, new_out_channels, kernel_size=kernel_size, stride=stride, padding=padding),
                                    nn.BatchNorm2d(new_out_channels),
                                    nn.ReLU(inplace=True)
                                )
                                total_params = count_params(net)
                            else:
                                break

                            # Update the next layer size
                            next_layer_size = new_out_channels

                            # Update the total params
                            total_params = count_params(net)
                            break

        # Update the total params after potential changes
        total_params = count_params(net)

        # Check if the model is already within the parameter limit
        if total_params <= 500000:
            break

        # If we've gone through all layers and still exceed the limit, we need to reduce the number of classes
        if out_shape[0] > 1:
            out_shape[0] -= 1
            net.classifier[-1] = nn.Linear(next_layer_size * 6 * 6, out_shape[0])
            total_params = count_params(net)

    return net, prm_copy, in_shape
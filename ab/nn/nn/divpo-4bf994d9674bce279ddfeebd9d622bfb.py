import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override instruction
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.batchnorm1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            momentum=prm.get('momentum', 0.9)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_input_resolution(self):
        # Define the input resolution based on the first layer's kernel size and possible padding
        kernel_size = self.conv1.kernel_size[0]
        padding = self.conv1.padding[0]
        return (kernel_size, kernel_size), (32, 32)

    def get_output_feature_map_shape(self, input_shape):
        # Calculate and return the shape of the feature maps after the first convolution
        batch_size = input_shape[0]
        input_size = (input_shape[1], *input_shape[2:])
        output_size = self.conv1(torch.zeros(batch_size, *input_size, device=self.device)).shape[1:]
        return output_size

    def get_equivalent_layer(self, prm):
        # This layer has equivalent single-layer options that meet the width budget
        return nn.Conv2d(32, num_classes, kernel_size=3, padding=1, bias=False)

    def get_regress_weights(self):
        # Define a simple linear layer for regression (weight only)
        return [self.classifier[1].weight.view(-1)]

    def get_classifier(self):
        # Return the final classifier with a unique name
        return nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.classifier[-1].out_features)
        ).to(self.device)

    def get_aux_heads(self, prm):
        # Define additional heads for auxiliary tasks (if budget allows)
        aux_heads = []
        if prm.get('aux_loss', False):
            aux_in_features = 32 * 6 * 6
            for _ in range(2):
                aux_heads.append(nn.Linear(aux_in_features, 10).to(self.device))
                aux_in_features = aux_heads[-1].in_features
        return aux_heads

    def get_hyperparameters(self):
        # Define the first layer's initial kernel size and stride
        kernel_size = 3
        stride = 1
        return {
            'lr': 0.01,
            'momentum': 0.9,
            'dropout': 0.2,
            'kernel_size': kernel_size,
            'stride': stride
        }

    def get_memory_budget(self):
        # Calculate the memory budget after the first convolution
        input_size = (32, 32, 32)
        output_size = self.get_output_feature_map_shape(input_size)
        params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (params * 4 + output_size[0] * output_size[1] * 4) / 1024 / 1024  # in MB

    def get_latency_budget(self):
        # Estimate the latency budget based on the layer dimensions and training setup
        input_size = (32, 32, 3)
        output_size = self.get_output_feature_map_shape(input_size)
        return 0.1 + (output_size[0] * output_size[1] * output_size[0] * 2) / 1000  # in ms

    def profile(self, input_size):
        # Profile memory and compute requirements for the first few layers
        input_tensor = torch.zeros(*input_size, device=self.device)
        hooks = []
        for name, module in self._modules.items():
            if name in ['conv1', 'batchnorm1', 'avgpool']:
                hook = module.register_forward_hook(lambda module, input, output: output.detach())
                hooks.append(hook)
            if len(hooks) >= 3:
                break

        # Forward pass to collect outputs
        with torch.no_grad():
            output = self.forward(input_tensor)

        # Analyze memory and compute requirements
        mem_usage = torch.cuda.memory_allocated(self.device) / (1024 * 1024)  # in MB
        flops = 0
        for hook in hooks:
            hook.remove()
            output_size = output.shape
            flops += torch.prod(torch.tensor(output_size)).item() * input_tensor.shape[1]

        return mem_usage, flops

    def get_best_channels(self, prm, valid_channels):
        # Find the best number of channels for the first convolution (32-64)
        best_channels = None
        best_error = float('inf')
        input_size = (3, 32, 32)
        for channels in range(32, 65, 16):
            if channels in valid_channels:
                self.conv1 = nn.Conv2d(channels, 32, kernel_size=3, padding=1, bias=False)
                self.batchnorm1 = nn.BatchNorm2d(32)
                mem_usage, _ = self.profile(input_size)
                error = abs(32 - 32)  # target 32 channels
                if mem_usage <= prm.get('mem_budget', 500) and error < best_error:
                    best_channels = channels
                    best_error = error
        return best_channels

def train_loop(model, device, train_data, prm):
    model.train_setup(prm)
    model.to(device)
    optimizer = model.optimizer
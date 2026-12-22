import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, out_shape[0])
        )

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()


def check_accuracy(loader, model, criterion, device="cuda"):
    model.eval()
    num_correct = 0
    num_samples = 0
    losses = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            scores = model(x)
            _, predictions = scores.max(1)
            num_correct += (predictions == y).sum()
            num_samples += predictions.size(0)

            loss = criterion(scores, y)
            losses.append(loss.item())

    print(f"Got {num_correct}/{num_samples} with accuracy {float(num_correct)/float(num_samples)*100:.2f}")
    print(f"Avg loss: {sum(losses) / len(losses)}")


def train_model(train_data, test_data, prm, device):
    in_shape = train_data.dataset.data.shape
    out_shape = train_data.dataset.classes
    model = Net(in_shape, out_shape, prm, device)
    criterion = nn.CrossEntropyLoss()
    model.train_setup(prm)
    print("Training...")
    for epoch in range(prm.get('epochs', 10)):
        model.learn(train_data)
        check_accuracy(test_data, model, criterion, device)
    return model


def get_model_complexity_info(model, input_size, as_string=True, print_per_layer_stat=True, as_embedded_txt=False):
    import numpy as np
    import torch

    net = model
    net.eval()

    flops = 0
    for module in net.modules():
        if isinstance(module, torch.nn.Conv2d):
            conv_flops = (module.in_channels *
                          module.kernel_size[0] *
                          module.kernel_size[1] *
                          module.out_channels)
            # assuming no groups
            conv_flops *= module.stride[0] * module.stride[1]
            flops += conv_flops
        elif isinstance(module, torch.nn.Linear):
            # assuming in_features equals input_size[1]
            linear_flops = module.in_features * module.out_features
            flops += linear_flops

    params = sum(p.numel() for p in net.parameters())

    if as_string:
        if print_per_layer_stat:
            return "{:<30} {:>8,} MAdds (:.3f %) {:>12,} params".format(
                str(model), flops / 1e6, 100. * flops / (flops + params), params)
        else:
            return "{:<30} {:>8,} MAdds {:>12,} params".format(
                str(model), flops / 1e6, params)
    else:
        return flops, params


def prune_model(model, max_params):
    total_params = sum(p.numel() for p in model.parameters())
    if total_params > max_params:
        print(f"Total parameters {total_params} exceed the limit {max_params}.")
        # Sort layers by number of parameters
        layers = list(model.children())
        layer_params = [(layer, p.numel()) for layer, _ in model.named_children() for p in layer.parameters()]
        sorted_layers = sorted(layer_params, key=lambda x: x[1], reverse=True)

        # Prune layers until the parameter count is within the limit
        for layer, _ in sorted_layers:
            total_params = sum(p.numel() for p in model.parameters())
            if total_params <= max_params:
                break
            # Remove the last layer (smallest params)
            layers.pop()
            del layer
            print(f"Removed layer with {total_params} parameters.")

        # Reconstruct the model with the pruned layers
        new_model = nn.Sequential()
        for layer in layers:
            new_model.add_module(str(layer), layer)
        model = new_model

    return model


def prune_conv_bn_by_sparsity(model, sparsity):
    """
    Prune the weights and batch norm layers of the model by the specified sparsity.
    """
    def prune_conv_bn(m):
        if isinstance(m, (nn.Conv2d, nn.BatchNorm2d)):
            weight = m.weight.data
            num_prune = int(sparsity * weight.nelement())
            _, idx = weight.abs().flatten().kthvalue(num_prune)
            prune_idx = idx.cpu().numpy()
            mask = torch.ones_like(weight)
            mask.view(-1)[prune_idx] = 0
            m.weight.data *= mask
            if isinstance(m, nn.BatchNorm2d):
                m.weight.data[m.weight.data.abs() < 1e-5] = 0
                m.bias
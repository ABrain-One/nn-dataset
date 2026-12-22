import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum,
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_shape_and_train_before_backward(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_shape = (3, 32, 32)
    out_shape = (10,)
    model = Net(in_shape, out_shape, prm, device)
    inputs = torch.randn(*in_shape)
    labels = torch.randint(0, 10, (1,))
    try:
        model.train()
        model.learn(iter([(inputs, labels)]))
        return True
    except (ValueError, RuntimeError):
        return False

def bot_select_hyperparameters(prm):
    best_params = None
    best_error = 1.0
    for momentum in [0.0, 0.9]:
        for weight_decay in [0.0, 0.0005]:
            prm_local = {**prm, 'momentum': momentum, 'weight_decay': weight_decay}
            if check_shape_and_train_before_backward(prm_local):
                try:
                    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm_local, device=torch.device('cpu'))
                    params_count = model.count_params()
                    if params_count <= 500000:
                        try:
                            error_rate = model.evaluate(valid_data)
                            if error_rate < best_error:
                                best_error = error_rate
                                best_params = prm_local
                        except NotImplementedError:
                            continue
                except RuntimeError:
                    continue
    return best_params or prm

def model_training_data(in_shape, out_shape, prm):
    prm = bot_select_hyperparameters(prm)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model.features, model.classifier[0]

def get_unique_layer_names(layer_list):
    seen_names = set()
    unique_layers = []
    for layer in layer_list:
        if layer.__class__.__name__ not in seen_names:
            seen_names.add(layer.__class__.__name__)
            unique_layers.append(layer)
    return unique_layers

def create_layer_list(start_layers, layer_names, target_layer_name, input_channels, output_channels):
    layer_list = [start_layers.get(layer_name, None) for layer_name in layer_names]
    prev_channels = input_channels
    for layer in layer_list:
        if layer is not None:
            prev_channels = layer.out_channels if layer.out_channels is not None else prev_channels
    layer_list = [layer for layer in layer_list if layer is not None]
    
    if target_layer_name not in [layer.__class__.__name__ for layer in layer_list]:
        if layer_list:
            last_layer = layer_list[-1]
            prev_channels = last_layer.out_channels if last_layer.out_channels is not None else prev_channels
        target_layer = layer_by_name(target_layer_name)(prev_channels, output_channels)
        layer_list.append(target_layer)
    return layer_list

def layer_by_name(layer_name):
    if layer_name == "Conv2d":
        return nn.Conv2d
    elif layer_name == "BatchNorm2d":
        return nn.BatchNorm2d
    elif layer_name == "ReLU":
        return nn.ReLU
    elif layer_name == "MaxPool2d":
        return nn.MaxPool2d
    elif layer_name == "AdaptiveAvgPool2d":
        return nn.AdaptiveAvgPool2d
    elif layer_name == "Linear":
        return nn.Linear
    else:
        raise ValueError(f"Unknown layer name: {layer_name}")

def layer_count(layer_list):
    count = 0
    for layer in layer_list:
        if isinstance(layer, nn.Sequential):
            count += layer_count(layer)
        else:
            count += 1
    return count

def layer_output_shape(layer_list, input_shape):
    for layer in layer_list:
        if isinstance(layer, nn.Sequential):
            input_shape = layer_output_shape(layer, input_shape)
        else:
            try:
                output_size = layer(torch.rand(*input_shape)).shape
                input_shape = [output_size[1], output_size[2], output_size[3]]
            except:
                break
    return input_shape

def layer_input_channels(layer_list):
    for layer in layer_list:
        if isinstance(layer, nn.Sequential):
            return layer_input_channels(layer)
        else:
            return layer.in_channels
    return None

def layer_output_channels(layer_list):
    for layer in layer_list:
        if isinstance(layer, nn.Sequential):
            return layer_output_channels(layer)
        else:
            return layer.out_channels
    return None

def layer_output_features(layer_list, input_shape):
    output_shape = layer_output_shape(layer_list, input_shape)
    return output_shape[0] * output
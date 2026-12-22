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
        self.layer1 = self._make_layer(32, 32, 2, 1)
        self.layer2 = self._make_layer(32, 64, 2, 2)
        self.layer3 = self._make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, out_shape[0])
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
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
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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

def configure_optimizers(model, prm):
    return torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9),
        weight_decay=prm.get('weight_decay', 0.0005)
    )

def train_setup(model, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.train_setup(prm)
    return model, configure_optimizers(model, prm), nn.CrossEntropyLoss().to(device)

def learn(model, train_data):
    model.train()
    for inputs, labels in train_data:
        inputs, labels = inputs.to(model.device), labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria(outputs, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def in_shape_to_channels_first(in_shape):
    return (in_shape[1], in_shape[2], in_shape[3])

def get_equivalent_channels_first_shape(channels_last_shape):
    return (channels_last_shape[0],) + tuple(reversed(channels_last_shape[1:]))

def get_equivalent_channels_last_shape(channels_first_shape):
    return (channels_first_shape[0],) + tuple(reversed(channels_first_shape[1:]))

def validate_shape(shape):
    return len(shape) == 4 and shape[0] == 3

def check_shape_compatibility(model_in_shape, dataset_in_shape):
    if not validate_shape(dataset_in_shape):
        raise ValueError("Invalid dataset input shape.")
    if model_in_shape is not None and not validate_shape(model_in_shape):
        raise ValueError("Invalid model input shape.")
    if model_in_shape is not None and model_in_shape[0] == 1:
        raise ValueError("Model expects channels-first input shape (C x H x W), but got channels-last shape (H x W x C).")
    if model_in_shape is not None and dataset_in_shape != get_equivalent_channels_first_shape(model_in_shape):
        raise ValueError("Dataset input shape does not match model input shape.")
    if model_in_shape is None:
        return get_equivalent_channels_last_shape(dataset_in_shape)
    return dataset_in_shape

def get_model_input_shape(dataset_in_shape):
    return check_shape_compatibility(None, dataset_in_shape)

def get_dataset_input_shape(model_in_shape):
    return check_shape_compatibility(model_in_shape, None)

def get_combined_input_shape(model_in_shape, dataset_in_shape):
    return check_shape_compatibility(model_in_shape, dataset_in_shape)

def get_combined_input_shape_for_train(model, dataset_in_shape):
    if model is None:
        return get_dataset_input_shape(None)
    return get_combined_input_shape(model.in_shape, dataset_in_shape)

def get_combined_input_shape_for_eval(model, dataset_in_shape):
    if model is None:
        return get_dataset_input_shape(None)
    return get_combined_input_shape(model.in_shape, dataset_in_shape)

def get_combined_input_shape_for_inference(model, dataset_in_shape):
    if model is None:
        return get_dataset_input_shape(None)
    return get_combined_input_shape(model.in_shape, dataset_in_shape)

def get_combined_input_shape_for_train_and_eval(model, dataset_in_shape):
    if model is None:
        return get_dataset_input_shape(None)
    return get_combined_input_shape(model.in_shape, dataset_in_shape)

def get_combined_input_shape_for_train_and_inference(model, dataset_in_shape):
    if model is None:
        return get_dataset_input_shape(None)
    return get_combined_input_shape(model.in_shape, dataset_in_shape)

def get_combined_input_shape_for_eval_and_inference(model, dataset_in_shape):
    if model is None:
        return get_dataset_input_shape(None)
    return get_combined_input_shape(model.in_shape, dataset_in_shape)

def get_combined_input_shape_for_all(model, dataset_in_shape):
    if model is None:
        return get_dataset_input_shape(None)
    return get_combined_input_
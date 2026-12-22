import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.dropout(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def get_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    return model

def check_shape(shape):
    return isinstance(shape, tuple) and len(shape) == 4 and shape[1] in {1, 3}

def validate_shape(prm):
    if 'input_shape' not in prm:
        raise RuntimeError('Dataset shape is undefined')
    in_shape = prm['input_shape']
    if not check_shape(in_shape):
        raise RuntimeError(f'Invalid input shape {in_shape}')
    return in_shape

def get_dataset_shape(prm):
    try:
        return validate_shape(prm)
    except RuntimeError as e:
        print(e)
        return (3, 32, 32)

def make_scikit_learn_compatible(estimator):
    if not isinstance(estimator, torch.nn.Module):
        raise ValueError("Input must be a torch.nn.Module")
    
    class SklearnCompatibleWrapper(object):
        def __init__(self, model):
            self.model = model
            self.model.eval()
            self._is_fitted = False

        def fit(self, X, y):
            in_shape = (1, 3, 32, 32)
            out_shape = (1, 10)
            prm = {'lr': 0.01, 'momentum': 0.9, 'input_shape': in_shape}
            self.model.learn(list(zip(X, y)))
            self._is_fitted = True
            return self

        def predict(self, X):
            if not self._is_fitted:
                raise ValueError("Model must be fitted before prediction")
            X_tensor = torch.tensor(X, dtype=torch.float32)
            with torch.no_grad():
                self.model.eval()
                predictions = self.model(X_tensor)
                return predictions.numpy()

    return SklearnCompatibleWrapper(estimator)

def train_setup(prm):
    in_shape = get_dataset_shape(prm)
    model = get_model(in_shape, (10,), prm)
    return model

def target_func(prm):
    model = train_setup(prm)
    return make_scikit_compatible_wrapper(model).fit(X_train, y_train)

# Dummy data for compatibility
X_train = torch.randn(100, 3, 32, 32)
y_train = torch.randint(0, 10, (100,))

# Entry point
def main():
    prm = {'lr': 0.01, 'momentum': 0.9, 'input_shape': (3, 32, 32)}
    model = target_func(prm)
    print(model)

if __name__ == '__main__':
    main()
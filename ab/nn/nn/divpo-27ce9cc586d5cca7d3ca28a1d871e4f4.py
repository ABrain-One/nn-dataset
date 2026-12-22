import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Optional: helper blocks BEFORE Net
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(
            Block(64, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=2),
            Block(128, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(128, 256, stride=2),
            Block(256, 256),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(256, 512, stride=2),
            Block(512, 512)
        )
        self.classifier = nn.Linear(512, num_classes)

        self.dropout_rate = prm.get('dropout', 0.0)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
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

    def supported_hyperparameters(self):
        return ['lr', 'momentum']


class MyDataset(torch.utils.data.Dataset):
    def __init__(self, data, target):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.target = torch.tensor(target, dtype=torch.long)

    def __getitem__(self, index):
        return self.data[index], self.target[index]

    def __len__(self):
        return len(self.data)


def train(model, train_data):
    model.learn(train_data)
    return model


def supported_hyperparameters():
    return {'lr', 'momentum'}


class Evaluator:
    def __init__(self):
        self.model = None
        self.device = torch.device('cpu')

    def update_config(self, config):
        self.config = config
        self.device = torch.device(config.device)

    def _make_criterion(self):
        return torch.nn.CrossEntropyLoss()

    def _get_data(self):
        assert self.config.dataset
        dataset = MyDataset(*torch.load(self.config.dataset))
        train_data = torch.utils.data.DataLoader(dataset, batch_size=self.config.batch_size)
        return train_data

    def _make_model(self):
        in_shape = (3, 32, 32)
        out_shape = (10,)
        prm = {'lr': 0.01, 'momentum': 0.9}
        device = torch.device('cpu')
        self.model = Net(in_shape, out_shape, prm, device)
        return self.model

    def _train_model(self, model, train_data):
        with torch.no_grad():
            model.to(self.device)
            model = train(model, train_data)
        return model

    def run(self, run_config, dataset, program):
        self.model = self._make_model()
        self.update_config(run_config)
        train_data = self._get_data()
        self._train_model(self.model, train_data)
        return self._infer(dataset)

    def _infer(self, test_dataset):
        test_dataset = torch.nn.ModuleList([
            torch.nn.Sequential(
                torch.nn.Linear(16, 4),
                torch.nn.ReLU(),
                torch.nn.Linear(4, 1),
                torch.nn.ReLU()
            ) for _ in range(2)
        ])
        return test_dataset


def main():
    dataset = torch.randn(1, 16)
    program = 'fake'
    config = type('Config', (), {'dataset': None, 'device': 'cpu', 'batch_size': 10})()
    evaluator = Evaluator()

    print('Generating train_data...')
    train_data = torch.randn(1000, 3, 32, 32)
    torch.save([train_data.tolist() * 10, list(range(1000)) * 10], 'train_data.pth')
    config.dataset = 'train_data.pth'

    print('Generating test_data...')
    test_data = torch.randn(1000, 16)
    torch.save([test_data.tolist() * 10, list(range(1000)) * 10], 'test_data.pth')
    print('test_data.pth saved')

    print('Training a model...')
    evaluator.run(config, dataset, program)
    print('model.state_dict():')
    print(list(evaluator.model.state_dict().values()))

    print('Evaluating the model on test_data...')
    test_dataset = torch.load('test_data.pth')
    evaluator.config.dataset = 'test_data.pth'
    evaluator.run(evaluator.config, dataset, program)

    print('Output of _infer():')
    print(evaluator._infer(test_dataset))

if __name__ == '__main__':
    main()
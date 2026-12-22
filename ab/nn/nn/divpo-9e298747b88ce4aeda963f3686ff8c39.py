import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1, bias=False)
        self.batchnorm1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False)
        self.batchnorm2 = nn.BatchNorm2d(32)
        self.dropout1 = nn.Dropout2d(p=prm.get('dropout', 0.0))

        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
        self.batchnorm3 = nn.BatchNorm2d(64)
        self.dropout2 = nn.Dropout2d(p=prm.get('dropout', 0.0))

        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, out_shape[0])

        self.param_count = torch.prod(torch.tensor(self.get_param_stats()[1]))

    def forward(self, x):
        x = self.conv1(x)
        x = self.batchnorm1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.conv2(x)
        x = self.batchnorm2(x)
        x = self.relu(x)
        x = self.dropout1(x)

        x = self.conv3(x)
        x = self.batchnorm3(x)
        x = self.relu(x)
        x = self.dropout2(x)

        x = self.avgpool(x)
        x = self.global_avg_pool(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3.0)
            self.optimizer.step()

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def get_param_stats(self):
        total_params = 0
        total_flops = 0
        total_macs = 0
        total_memory_accesses = 0

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                total_flops += m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
                total_macs += m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1]
                total_memory_accesses += m.in_channels * m.out_channels * m.kernel_size[0] * m.kernel_size[1]

            if isinstance(m, (nn.Linear, nn.BatchNorm2d)):
                total_params += m.weight.numel()
                if m.bias is not None:
                    total_params += m.bias.numel()

        return total_params, total_flops, total_macs, total_memory_accesses
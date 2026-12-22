import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, momentum):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=momentum)
        )
        self.mask = None

    def forward(self, x):
        y = self.main(x)
        self.mask = torch.sum(torch.abs(y) > 1e-5, dim=1, keepdim=True).float()
        out = y / (self.mask + 1)
        return out

    def switch_to_sparse(self):
        B, C, H, W = self.mask.size()
        mask = self.mask.view(B, -1)
        index = mask.argsort(dim=-1, descending=True)
        rank = torch.arange(C).unsqueeze(0).expand_as(index)
        topk = (mask.cumsum(-1) < 2).long().argmin(-1)
        threshold = index.scatter_(-1, topk.unsqueeze(-1), topk.unsqueeze(-1)).float()

        for i in range(B):
            m = mask[i]
            t = threshold[i]
            v = self.main[i]
            v[m <= t] = 0
            self.main[i] = v

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True)
        )
        self.conv2 = Block(32, 64, momentum=prm['momentum'])
    
        self.classifier = nn.Sequential(
            nn.Linear(64, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = torch.sum(x, dim=(2, 3))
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
            self.optimizer.step()
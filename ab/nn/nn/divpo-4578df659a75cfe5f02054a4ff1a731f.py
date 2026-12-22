import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.conv1 = nn.Conv2d(in_shape[1], 32, kernel_size=3, padding=1,bias=False)
        self.conv1 = nn.Sequential(self.conv1,nn.BatchNorm2d(32),nn.ReLU(inplace=True))
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2,padding=0,dilation=1)
        self.object1=self.build_block(32,32,3,True,prm)
        self.object2=self.build_block(32,64,4,True,prm)
        self.object3=self.build_block(64,128,6,True,prm)
        self.object4=self.build_block(128,256,3,False,prm)
        self.avgpool = nn.AdaptiveAvgPool2d((6,6))
        self.classifer=nn.Linear(256*6*6, out_shape[0])

        self._key_params = sorted(prm.keys())
        self._hyper_params = [prm[k] for k in self._key_params]

        self._prms = prm
        self._device = device
        self.in_shape = in_shape
        self.out_shape = out_shape


        self._build_net()

    def build_block(self,input,output,size,pooling,prm):
        block=[]
        for i in range(1,size+1):
            block.append(nn.Conv2d(input,output,kernel_size=3 if i==1 else 1,padding=1 if i==1 else 0,bias=False))
            block.append(nn.BatchNorm2d(output))
            block.append(nn.ReLU(inplace=True))
            input=output
        if pooling:
            block.append(nn.MaxPool2d(2))
        return nn.Sequential(*block)

    def _build_net(self):
        self.conv1=self.conv1.to(self._device)
        self.object1=self.object1.to(self._device)
        self.object2=self.object2.to(self._device)
        self.object3=self.object3.to(self._device)
        self.object4=self.object4.to(self._device)
        self.classifer=self.classifer.to(self._device)


    def forward(self, x):
        x=self.conv1(x)
        x=self.maxpool(x)
        x=self.object1(x)
        x=self.object2(x)
        x=self.object3(x)
        x=self.object4(x)
        x=self.avgpool(x)
        x=x.view(x.size(0),-1)
        x=self.classifer(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3.0)
            self.optimizer.step()
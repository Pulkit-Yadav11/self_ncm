
import torch
import torch.nn as nn

class LinearModel(nn.Module):
    def __init__(self):         #constructor
        super().__init__()

        self.linear=nn.Linear(1,1)          # Creating a layer (no of ip feat,no of op feat),PyTorch automatically initializes the weight and bias.

    def forward(self,x): #forward method to flow info thouggh model
        return self.linear(x)


# model=LinearModel()
# x=torch.tensor([[1.0],[2.0],[3.0]])   #trained in 3 batches
# pred=model(x)
# print(pred)

# for name, parameter in model.named_parameters():
#     print(name, parameter)

# print(model.linear.weight)
# print(model.linear.bias)



import torch
from torch.utils.data import TensorDataset
x = torch.tensor([[1.], [2.], [3.], [4.], [5.]])
y = torch.tensor([[2.], [4.], [6.], [8.], [10.]])

dataset = TensorDataset(x, y)

print(dataset[0])
print(len(dataset))

from torch.utils.data import DataLoader

dataloader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=True
)

for batch_x, batch_y in dataloader:
    print(batch_x)
    print(batch_y)



model=LinearModel() #model

criterion=nn.MSELoss()   #loss function

optimizer=torch.optim.SGD(model.parameters(),lr=0.01)   # optimizer

for epoch in range(100):
    for batch_x,batch_y in dataloader:
        pred=model(x)
        loss=criterion(pred,y)

        #calculate the gradient
        optimizer.zero_grad()
        loss.backward()

    #update hyperparameters like w and b
        optimizer.step()

        if epoch%10==0:
            print(f"epoch : {epoch},loss: {loss.item():.4f}")

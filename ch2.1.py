import torch

z=torch.randn(2,3,4)  # 2 batch ,3 sequence and 4 dimension


codebook=torch.rand(8,4)  # 8 vecor of dim=4

dist=torch.cdist(       #calc dist
    z.reshape(-1,4),        #reshaped og z to 6,4, 2*3
    codebook,
    p=2             #euclildian dist
)**2

code_ids=dist.argmin(dim=-1)        #chooses 6 only 2*3 nd closest codebook entry

quantized=codebook[code_ids]    #get actual cb vector

quantized = quantized.reshape(2, 3, 4)


print("Input shape:", z.shape)
print("Codebook shape:", codebook.shape)
print("Distance shape:", dist.shape)
print("Code IDs shape:", code_ids.shape)
print("Quantized shape:", quantized.shape)
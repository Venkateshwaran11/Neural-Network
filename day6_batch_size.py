import torch


# 10 training examples
x_train = torch.arange(1,11)

batch_size=4

for start in range(0, len(x_train),batch_size):
    batch = x_train[start:start + batch_size]

    print("Batch:", batch.tolist())

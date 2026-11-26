import torch
import torch.nn as nn

# Training data
x_train = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0]
])

y_train = torch.tensor([
    [2.0],
    [4.0],
    [6.0],
    [8.0],
    [10.0]
])

learning_rates = [0.001, 0.01, 0.05]

for lr in learning_rates:

    # Use the same initial weights for each experiment
    torch.manual_seed(42)

    model = nn.Linear(1, 1)

    loss_function = nn.MSELoss()

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr
    )

    for epoch in range(200):

        predictions = model(x_train)

        loss = loss_function(
            predictions,
            y_train
        )

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

    print("Learning rate:", lr)
    print("Final loss:", loss.item())
    print()
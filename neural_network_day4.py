import torch
import torch.nn as nn



x_train = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0],
    [5.0]
])

y_train = torch.tensor([
    [1.0],
    [4.0],
    [9.0],
    [16.0],
    [25.0]
]
)

# test data

x_test = torch.tensor([[2.5],[3.5],[4.5]])

y_test = torch.tensor([[6.25],[12.25],[20.25]])
#neural network model
model = nn.Sequential(
    nn.Linear(1, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)

# training

loss_function = nn.MSELoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)


# Train the model

for epoch in range(2000):

    predictions = model(x_train)
    loss = loss_function(predictions, y_train)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Final loss",loss.item())

model.eval()

with torch.no_grad():

    train_predictions = model(x_train)
    test_predictions = model(x_test)

    train_loss = loss_function(
        train_predictions,
        y_train
    )

    test_loss = loss_function(
        test_predictions,
        y_test
    )

print("72 line Training loss:", train_loss.item())
print("73 line Testing loss:", test_loss.item())
with torch.no_grad():
    print("Test predictions:")

    for x, y, prediction in zip(
        x_test,
        y_test,
        test_predictions
    ):
        print(
            f"Input: {x.item()}, "
            f"Expected: {y.item()}, "
            f"Predicted: {prediction.item():.2f}"
        )
#Test the trained model
with torch.no_grad():
    test_input = torch.tensor([[6.0]])
    result = model(test_input)
    print("Input: ",test_input.item())
print("\nAfter training:",result)

model.eval()

with torch.no_grad():
    test_values = torch.tensor([
        [6.0],
        [7.0],
        [8.0],
        [9.0],
        [10.0]
    ])

    predictions = model(test_values)

    for x, prediction in zip(test_values, predictions):
        print(
            f"Input: {x.item():.0f}, "
            f"Predicted: {prediction.item():.2f}, "
            f"Expected: {x.item() ** 2:.2f}"
        )
with torch.no_grad():
    test_values = torch.tensor([
        [2.5],
        [3.5],
        [4.5]
    ])

    predictions = model(test_values)

    for x, prediction in zip(test_values, predictions):
        print(
            f"Input: {x.item()}, "
            f"Predicted: {prediction.item():.2f}, "
            f"Expected: {x.item() ** 2:.2f}"
        )


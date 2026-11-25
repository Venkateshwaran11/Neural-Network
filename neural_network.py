import torch
import torch.nn as nn

#Training examples

x_train = torch.tensor([
    [1.0],[2.0],[3.0],[4.0],[5.0]
])

# y_train = torch.tensor([
#     [2.0],[4.0],[6.0],[8.0],[10.0]
# ])

y_train = torch.tensor([
    [3.0],[5.0],[7.0],[9.0],[11.0]
])

#Create a simple neural network model
model = nn.Linear(1,1) # Creates a  trainable linear layer.

#loss function and optimizer

loss_function = nn.MSELoss() # Measures prediction error
optimizer = torch.optim.SGD(model.parameters(), lr=0.01) # Updates model parameters.

print("Before training:")
print(model(x_train))


for epoch in range(2000):
    #Forward pass
    predictions = model(x_train)

    #calculate error
    loss = loss_function(predictions, y_train)

    #Backpropagation
    optimizer.zero_grad()
    loss.backward()

    # Update weights
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(f'Epoch [{epoch + 1}/1000], Loss: {loss.item():.4f}')

# Test the trained model
with torch.no_grad():
    test_input = torch.tensor([[10.0]])
    # test_input = torch.tensor([[6.0]])
    result = model(test_input)
print("\nAfter training:")
print("Learned weight:", model.weight.item())
print("Learned bias:", model.bias.item())
print("Input: 10")
print("Predicted output:", result.item())
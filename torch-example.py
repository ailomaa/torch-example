import torch
import torch.nn as nn

# prepare to use GPU (fallback to CPU)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# 1. Simple model
model = nn.Linear(1, 1).to(device)

# 2. Input data
x = torch.linspace(0, 10, steps=10).unsqueeze(1).to(device)

# 3. Run model (inference)
with torch.no_grad():
    y = model(x)

# 4. Save output to a text file
output = torch.cat([x, y], dim=1)  # combine input + output
torch.save(output, "output.pt")

# Also save as a readable text file
with open("output.txt", "w") as f:
    for xi, yi in zip(x, y):
        f.write(f"{xi.item():.4f}, {yi.item():.4f}\n")

print("Saved output to output.pt and output.txt")

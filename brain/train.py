
import torch
import torch.nn.functional as F
from neo_model import NeoTransformer, NeoConfig

config = NeoConfig()
device = "cuda" if torch.cuda.is_available() else "cpu"

model = NeoTransformer(config).to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.0002
)

def train(text, epochs=10):
    data = torch.tensor(
        list(text.encode("utf-8")),
        dtype=torch.long,
        device=device
    )

    if len(data) < 2:
        raise ValueError("Training text is too short.")

    model.train()

    for epoch in range(epochs):
        x = data[:-1].unsqueeze(0)
        y = data[1:].unsqueeze(0)

        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, 256),
            y.reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Epoch {epoch + 1}: loss={loss.item():.4f}")

    torch.save(model.state_dict(), "neo_v10.pt")
    print("Neo V10 checkpoint saved!")

if __name__ == "__main__":
    train("Hello. I am Neo AI. I am learning language.", 10)

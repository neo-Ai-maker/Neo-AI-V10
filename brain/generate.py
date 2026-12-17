
import torch
from neo_model import NeoTransformer, NeoConfig

config = NeoConfig()
device = "cuda" if torch.cuda.is_available() else "cpu"

model = NeoTransformer(config).to(device)

def load_model(path="neo_v10.pt"):
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()

def generate(prompt, max_tokens=100):
    tokens = list(prompt.encode("utf-8"))
    x = torch.tensor([tokens], dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(max_tokens):
            x = x[:, -config.block_size:]
            logits = model(x)
            next_token = torch.multinomial(
                torch.softmax(logits[:, -1, :], dim=-1),
                num_samples=1
            )
            x = torch.cat([x, next_token], dim=1)

    return bytes(x[0].tolist()).decode(
        "utf-8", errors="replace"
    )

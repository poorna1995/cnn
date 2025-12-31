import torch


def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"Model saved at {path}")


def load_model(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    print("Model loaded successfully")
    return model

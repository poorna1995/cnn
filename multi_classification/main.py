import torch.nn as nn
import torch.optim as optim

from config import DEVICE, NUM_EPOCHS, LEARNING_RATE, MODEL_PATH
from model import CNN
from data_loading import get_dataloaders
from train import train_model
from evaluate import evaluate_model
from utils import save_model, load_model
from predict import predict_image


def main():
    train_loader, test_loader = get_dataloaders()

    model = CNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    train_model(model, train_loader, criterion, optimizer, DEVICE, NUM_EPOCHS)
    evaluate_model(model, test_loader, DEVICE)

    save_model(model, MODEL_PATH)

    loaded_model = load_model(CNN(), MODEL_PATH, DEVICE)
    prediction = predict_image("image.png", loaded_model, DEVICE)
    print("Predicted Digit:", prediction)


if __name__ == "__main__":
    main()

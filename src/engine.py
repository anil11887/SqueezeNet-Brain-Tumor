import torch

def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device
):

    # Enable training mode
    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in dataloader:

        # Move data to CPU or GPU
        images = images.to(device)
        labels = labels.to(device)

        # Clear previous gradients
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation
        outputs = model(images)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backward propagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Calculate batch statistics
        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Training DataLoader is empty.")

    # Calculate epoch statistics
    epoch_loss = running_loss / total_samples

    epoch_accuracy = (
        correct_predictions / total_samples
    ) * 100

    return {
        "loss": epoch_loss,
        "accuracy": epoch_accuracy
    }

@torch.inference_mode()
def validate_one_epoch(
    model,
    dataloader,
    criterion,
    device
):

    # Enable evaluation mode
    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    for images, labels in dataloader:

        # Move data to CPU or GPU
        images = images.to(device)
        labels = labels.to(device)

        # Forward propagation
        outputs = model(images)

        # Calculate validation loss
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        running_loss += loss.item() * batch_size

        # Calculate predictions
        predictions = outputs.argmax(dim=1)

        correct_predictions += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Validation DataLoader is empty.")

    epoch_loss = running_loss / total_samples

    epoch_accuracy = (
        correct_predictions / total_samples
    ) * 100

    return {
        "loss": epoch_loss,
        "accuracy": epoch_accuracy
    }

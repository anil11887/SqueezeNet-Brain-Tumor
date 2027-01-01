from pathlib import Path
import torch

def save_checkpoint(state, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save(state, path)

def load_checkpoint(path, device="cpu"):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=True
    )

    return checkpoint


class EarlyStopping:

    def __init__(self, patience=10, min_delta=0.0):

        self.patience = patience
        self.min_delta = min_delta

        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_accuracy):

        if self.best_score is None:

            self.best_score = val_accuracy

        elif val_accuracy > self.best_score + self.min_delta:

            self.best_score = val_accuracy

            self.counter = 0

        else:

            self.counter += 1

            print(
                f"EarlyStopping counter: "
                f"{self.counter}/{self.patience}"
            )

            if self.counter >= self.patience:

                self.early_stop = True

        return self.early_stop
import torch

from src.utils import (
    save_checkpoint,
    load_checkpoint
)


def test_checkpoint_save_and_load(tmp_path):

    path = tmp_path / "test_checkpoint.pth"

    state = {
        "epoch": 5,
        "val_accuracy": 90.0,
        "model_state_dict": {
            "weight": torch.tensor([1.0, 2.0])
        }
    }

    save_checkpoint(state, path)

    assert path.exists()

    loaded_state = load_checkpoint(
        path,
        device="cpu"
    )

    assert loaded_state["epoch"] == 5

    assert loaded_state["val_accuracy"] == 90.0

    assert torch.equal(
        loaded_state["model_state_dict"]["weight"],
        state["model_state_dict"]["weight"]
    )
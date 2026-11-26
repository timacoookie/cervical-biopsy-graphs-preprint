"""Raw BEST, learning-rate changes and termination of graph teacher training."""
import hashlib


def decision(epoch, best_epoch, last_drop, stop):
    early = (epoch >= stop["min_stop_epoch"]
             and epoch - best_epoch >= stop["no_new_raw_best_epochs"]
             and (last_drop is None or epoch - last_drop >= stop["epochs_after_last_actual_lr_drop"]))
    maximum = epoch >= stop["max_epoch_total"]
    return {"finished": early or maximum, "reason": "MAX_EPOCHS" if maximum else "EARLY_STOP" if early else None,
            "early_stop": early, "max_epochs": maximum, "epoch": epoch}



def model_sha(model):
    """Fingerprint model parameters and fixed buffers in state-dict order."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()

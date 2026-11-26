import torch

import os

import pandas as pd

import glob


from torch.optim.lr_scheduler import _LRScheduler


class WarmUpLR(_LRScheduler):
    def __init__(self, optimizer, warmup_epochs, base_lr):
        self.warmup_epochs = warmup_epochs
        super().__init__(optimizer)

    def get_lr(self):
        scale = min(1.0, (self.last_epoch + 1) / self.warmup_epochs)
        return [lr * scale for lr in self.base_lrs]


def get_criterion(criterion):
    if criterion == "ce":
        return torch.nn.CrossEntropyLoss()
    elif criterion == "bce":
        return torch.nn.BCEWithLogitsLoss()
    else:
        raise ValueError(f"Unknown criterion: {criterion}. Supported: 'ce', 'bce'")


def get_optimizer(args, model):
    opt = args.Model.optimizer.which
    if opt == "adam":
        lr = args.Model.optimizer.adam_config.lr
        weight_decay = args.Model.optimizer.adam_config.weight_decay
        optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay
        )
        return optimizer, lr
    elif opt == "adamw":
        lr = args.Model.optimizer.adamw_config.lr
        weight_decay = args.Model.optimizer.adamw_config.weight_decay
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay
        )
        return optimizer, lr


def get_scheduler(args, optimizer, base_lr):
    sch = args.Model.scheduler.which
    warmup = args.Model.scheduler.warmup
    warmup_scheduler = WarmUpLR(optimizer, warmup, base_lr) if warmup > 0 else None
    if sch == "step":
        step_size = args.Model.scheduler.step_config.step_size
        gamma = args.Model.scheduler.step_config.gamma
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        return scheduler, warmup_scheduler
    elif sch == "multi_step":
        milestones = args.Model.scheduler.multi_step_config.milestones
        gamma = args.Model.scheduler.multi_step_config.gamma
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=gamma
        )
        return scheduler, warmup_scheduler
    elif sch == "exponential":
        gamma = args.Model.scheduler.exponential_config.gamma
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
        return scheduler, warmup_scheduler
    elif sch == "cosine":
        T_max = args.Model.scheduler.cosine_config.T_max
        eta_min = args.Model.scheduler.cosine_config.eta_min
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=T_max, eta_min=eta_min
        )
        return scheduler, warmup_scheduler
    elif sch == "none":
        return None, warmup_scheduler


def _delete_best_pth_files(now_log_dir):
    pth_files = glob.glob(os.path.join(now_log_dir, "*.pth"))

    for file in pth_files:
        if "Best" in os.path.basename(file):
            os.remove(file)


def save_best_model(args, model_state_dict, best_epoch):
    save_path = os.path.join(args.Logs.now_log_dir, f"Best_EPOCH_{best_epoch}.pth")
    _delete_best_pth_files(args.Logs.now_log_dir)
    torch.save(model_state_dict, save_path)


def save_last_model(args, model_state_dict, last_epoch):
    save_path = os.path.join(args.Logs.now_log_dir, f"Last_EPOCH_{last_epoch}.pth")
    torch.save(model_state_dict, save_path)


def save_log(args, epoch_info_log, best_epoch, process_pipeline):
    log_df = pd.DataFrame(epoch_info_log)
    log_df.to_csv(
        os.path.join(
            args.Logs.now_log_dir,
            f"Log_seed{args.General.seed}_{args.Dataset.DATASET_NAME}_{args.General.MODEL_NAME}.csv",
        ),
        index=False,
    )
    print("Global Log CSV Saved!")
    if process_pipeline == "Train_Test":
        return
    best_df = log_df[log_df["epoch"] == best_epoch]
    best_df.to_csv(
        os.path.join(
            args.Logs.now_log_dir,
            f"Best_Log_seed{args.General.seed}_{args.Dataset.DATASET_NAME}_{args.General.MODEL_NAME}.csv",
        ),
        index=False,
    )
    print("Best Log CSV Saved!")


def model_select(
    REVERSE,
    args,
    mil_model_state_dict,
    val_metrics,
    best_model_metric,
    best_val_metric,
    epoch,
    best_epoch,
):
    if val_metrics == None:
        return best_val_metric, best_epoch
    if REVERSE and val_metrics[best_model_metric] < best_val_metric:
        best_epoch = epoch + 1
        best_val_metric = val_metrics[best_model_metric]
        save_best_model(args, mil_model_state_dict, best_epoch)

    elif not REVERSE and val_metrics[best_model_metric] > best_val_metric:
        best_epoch = epoch + 1
        best_val_metric = val_metrics[best_model_metric]
        save_best_model(args, mil_model_state_dict, best_epoch)
    return best_val_metric, best_epoch

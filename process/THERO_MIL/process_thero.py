import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import time
import traceback


from modules.THERO_MIL.thero_mil import T_HERO_MIL
from utils.process_utils import get_process_pipeline
from utils.wsi_utils import WSI_Dataset
from utils.general_utils import set_global_seed, init_epoch_info_log, add_epoch_info_log, early_stop
from utils.model_utils import (
    get_optimizer,
    get_scheduler,
    get_criterion,
    save_last_model,
    save_log,
    model_select,
)
from utils.loop_utils import hero_mil_val_loop


def thero_mil_train_loop(device, model, loader, optimizer, scheduler):
    model.train()
    total_loss_accum = 0

    loss_breakdown = {
        "final_cls_loss": 0,
        "initial_cls_loss": 0,
        "ranking_loss": 0,
        "consistency_loss": 0,
    }

    start = time.time()

    progress_bar = tqdm(loader, desc="Train Batch", leave=False, colour="white")

    for data, label in progress_bar:
        data = data.to(device).float()
        label = label.to(device).long()

        optimizer.zero_grad()

        results = model(data, label=label)

        loss_dict = model.compute_total_loss(
            results["logits_initial"], results["logits_final"], label, results["losses"]
        )

        loss = loss_dict["total_loss"]

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        progress_bar.set_postfix(loss=f"{loss.item():.4f}")

        total_loss_accum += loss.item()
        for k in loss_breakdown.keys():
            if k in loss_dict:
                loss_breakdown[k] += loss_dict[k].item()

    if scheduler:
        scheduler.step()

    cost_time = time.time() - start
    avg_total_loss = total_loss_accum / len(loader)
    avg_breakdown = {k: v / len(loader) for k, v in loss_breakdown.items()}
    avg_breakdown["total"] = avg_total_loss

    return avg_breakdown, cost_time


def process_THERO_MIL(args):

    print("Loading Datasets...")
    train_dataset = WSI_Dataset(args.Dataset.dataset_csv_path, "train")
    val_dataset = WSI_Dataset(args.Dataset.dataset_csv_path, "val")
    test_dataset = WSI_Dataset(args.Dataset.dataset_csv_path, "test")

    process_pipeline = get_process_pipeline(val_dataset, test_dataset)
    args.General.process_pipeline = process_pipeline

    generator = torch.Generator()
    generator.manual_seed(args.General.seed)
    set_global_seed(args.General.seed)
    num_workers = args.General.num_workers

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        pin_memory=True,
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=1, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    print("DataLoader Ready!")

    print(f"Initializing T-HERO (WIKG Backbone + Hypergraph)... Device: {args.General.device}")
    device = torch.device(f"cuda:{args.General.device}" if torch.cuda.is_available() else "cpu")

    text_prompts = getattr(args.Model, "text_prompts", None)
    aux_weight = getattr(args.Model, "aux_loss_weight", 0.4)

    mil_model = T_HERO_MIL(
        in_dim=args.Model.in_dim,
        dim_hidden=args.Model.dim_hidden,
        topk=args.Model.topk,
        num_classes=args.General.num_classes,
        dropout=args.Model.dropout,
        clip_model_name=args.Model.clip_model_name,
        text_prompts=text_prompts,
        gamma=args.Model.gamma,
        delta=args.Model.delta,
        aux_loss_weight=aux_weight,
    )
    mil_model.to(device)

    total_params = sum(p.numel() for p in mil_model.parameters())
    trainable_params = sum(p.numel() for p in mil_model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    print(f"\n{'=' * 40}\n MODEL PARAMETERS INFO\n{'=' * 40}")
    print(f" Total Params:     {total_params / 1e6:.2f} M")
    print(f" Trainable Params: {trainable_params / 1e6:.2f} M")
    print(f" Frozen Params:    {frozen_params / 1e6:.2f} M\n{'=' * 40}\n")

    optimizer, base_lr = get_optimizer(args, mil_model)
    scheduler, warmup_scheduler = get_scheduler(args, optimizer, base_lr)
    val_criterion = get_criterion(args.Model.criterion)
    warmup_epoch = args.Model.scheduler.warmup

    epoch_info_log = init_epoch_info_log()
    best_model_metric = args.General.best_model_metric
    REVERSE = False
    best_val_metric = -float("inf")
    if best_model_metric == "val_loss":
        REVERSE = True
        best_val_metric = float("inf")
    best_epoch = 1

    print("Start Process!")
    print(f"Pipeline: {process_pipeline} | Best Metric: {best_model_metric}")

    try:
        for epoch in tqdm(range(args.General.num_epochs), colour="GREEN", desc="Epoch"):
            if epoch + 1 <= warmup_epoch:
                now_scheduler = warmup_scheduler
            else:
                now_scheduler = scheduler

            train_loss_dict, cost_time = thero_mil_train_loop(
                device, mil_model, train_dataloader, optimizer, now_scheduler
            )
            train_loss_total = train_loss_dict["total"]

            val_loss, val_metrics, test_loss, test_metrics = None, None, None, None

            if process_pipeline == "Train_Val_Test":
                val_loss, val_metrics = hero_mil_val_loop(
                    device, args.General.num_classes, mil_model, val_dataloader, val_criterion
                )
                test_loss, test_metrics = hero_mil_val_loop(
                    device, args.General.num_classes, mil_model, test_dataloader, val_criterion
                )
            elif process_pipeline == "Train_Val":
                val_loss, val_metrics = hero_mil_val_loop(
                    device, args.General.num_classes, mil_model, val_dataloader, val_criterion
                )
                test_loss, test_metrics = 0.0, {}
            elif process_pipeline == "Train_Test":
                if epoch + 1 == args.General.num_epochs:
                    test_loss, test_metrics = hero_mil_val_loop(
                        device, args.General.num_classes, mil_model, test_dataloader, val_criterion
                    )

            FAIL = "\033[91m"
            ENDC = "\033[0m"

            print("\n----------------INFO----------------\n")
            print(
                f"{FAIL}EPOCH:{ENDC}{epoch + 1}  Cost_Time:{cost_time:.2f}s\n"
                f"  {FAIL}Train Losses:{ENDC}\n"
                f"    Total:       {train_loss_dict['total']:.4f}\n"
                f"    CLS (Final): {train_loss_dict['final_cls_loss']:.4f}\n"
                f"    CLS (Init):  {train_loss_dict['initial_cls_loss']:.4f}\n"
                f"    Consistency: {train_loss_dict['consistency_loss']:.4f}\n"
                f"    Ranking:     {train_loss_dict['ranking_loss']:.4f}\n"
                f"  {FAIL}Val_Loss:{ENDC} {val_loss}\n"
                f"  {FAIL}Test_Loss:{ENDC} {test_loss}\n"
            )

            if val_metrics:
                print(f"{FAIL}Val_Metrics:  {ENDC}{val_metrics}\n")
            if test_metrics:
                print(f"{FAIL}Test_Metrics: {ENDC}{test_metrics}\n")

            add_epoch_info_log(
                epoch_info_log,
                epoch,
                train_loss_total,
                val_loss,
                test_loss,
                val_metrics,
                test_metrics,
            )
            selection_metrics = (
                dict(val_metrics, val_loss=val_loss) if val_metrics is not None else None
            )
            best_val_metric, best_epoch = model_select(
                REVERSE,
                args,
                mil_model.state_dict(),
                selection_metrics,
                best_model_metric,
                best_val_metric,
                epoch,
                best_epoch,
            )

            target_len = len(epoch_info_log["epoch"])
            for k, v_list in epoch_info_log.items():
                if len(v_list) < target_len:
                    v_list.extend([None] * (target_len - len(v_list)))

            if early_stop(
                args, epoch_info_log, process_pipeline, epoch, mil_model.state_dict(), best_epoch
            ):
                print(f"Early stop triggered at epoch {epoch + 1}")
                break

        print(f"Saving final model at epoch {len(epoch_info_log['epoch'])}...")
        save_last_model(args, mil_model.state_dict(), len(epoch_info_log["epoch"]))

    except Exception as e:
        print("\n" + "!" * 30)
        print(f"[CRITICAL ERROR] Training crashed: {e}")
        traceback.print_exc()
        print("!" * 30 + "\n")
        raise

    finally:
        print(f"\n>>> Saving Logs (Best Epoch: {best_epoch}) <<<")
        try:
            if "epoch" in epoch_info_log and len(epoch_info_log["epoch"]) > 0:
                target_len = len(epoch_info_log["epoch"])
                for k, v_list in epoch_info_log.items():
                    if len(v_list) < target_len:
                        v_list.extend([None] * (target_len - len(v_list)))
            save_log(args, epoch_info_log, best_epoch, process_pipeline)
            print("Logs saved successfully.")
        except Exception as log_error:
            print(f"Failed to save logs in finally block: {log_error}")

        if "mil_model" in locals():
            del mil_model
        torch.cuda.empty_cache()

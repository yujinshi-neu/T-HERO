import os

from utils.general_utils import save_dataset_csv, print_args
from utils.yaml_utils import save_yaml
from process.THERO_MIL.process_thero import process_THERO_MIL


def process(args, yaml_path, options):
    if args.General.MODEL_NAME != "THERO_MIL":
        raise ValueError("General.MODEL_NAME must be THERO_MIL")
    os.makedirs(args.Logs.now_log_dir, exist_ok=True)
    save_dataset_csv(args)
    save_yaml(args, yaml_path, options)
    print_args(args)
    process_THERO_MIL(args)

import glob
ROOT_IN = "/kaggle/input/datasets/ariful21"
_found  = glob.glob("/kaggle/input/**/BraTS2020_training_data/content/data", recursive=True)
DATA_DIR = _found[0] if _found else f"{ROOT_IN}/brats-2020-dataset-3d-volume-2d-slices/archive/BraTS2020_training_data/content/data"
META_CSV = DATA_DIR.split("/BraTS2020_training_data")[0] + "/BraTS20 Training Metadata.csv"
NAME_MAP = f"{DATA_DIR}/name_mapping.csv"
PREV_DIR = f"{ROOT_IN}/previous-output"
ORIG_CKPT = {
    "unet":    f"{ROOT_IN}/trained-models/Standard U Net/best_unet.pth",
    "attunet": f"{ROOT_IN}/trained-models/Attention_UNet_Complete_Results/best_attention_unet.pth",
    "resunet": f"{ROOT_IN}/trained-models/ResUNet_Training_Backup/best_resunet.pth",
    "darunet": f"{ROOT_IN}/trained-models/DARUNet_Thesis_Pack/best_darunet.pth",
}
ORIG_SHA12 = {"unet": "ad5c4eaf9016", "attunet": "749de738bae9",
              "resunet": "f4ad416a5677", "darunet": "fcc2bce5eaf4"}
WORK = "/kaggle/working"
OUT  = f"{WORK}/outputs"
RUNS = f"{WORK}/runs"
N_SLICES = 155
SPLIT_SEED = 42
IMG_CHANNELS = ["FLAIR", "T1", "T1ce", "T2"]
CHMAP = {"NCR": 0, "ED": 1, "ET": 2}
